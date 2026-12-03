
import os
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import numpy as np
import tensorflow as tf


from flask import Flask, request, render_template_string
from PIL import Image
from werkzeug.utils import secure_filename

# Initialize Flask
app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "AgroVision_Final_Model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "AgroVision_Class_Names.json")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Load trained model
print("Loading AgroVision model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# Load class names
with open(CLASS_PATH, "r") as file:
    class_data = json.load(file)

if isinstance(class_data, list):
    class_names = class_data
elif isinstance(class_data, dict):
    if "class_names" in class_data:
        class_names = class_data["class_names"]
    else:
        class_names = [
            class_data[key]
            for key in sorted(
                class_data,
                key=lambda x: int(x) if str(x).isdigit() else str(x)
            )
        ]
else:
    raise ValueError("Unsupported class names JSON format.")

print(f"Loaded {len(class_names)} classes.")

# Check image extension
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

# Prepare image for prediction
def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image, dtype=np.float32)

    # Model contains its own Rescaling layer.
    # Do not normalize the image again here.
    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# Format disease name
def format_disease(name):
    parts = name.split("___")

    if len(parts) == 2:
        plant = parts[0].replace("_", " ")
        disease = parts[1].replace("_", " ")
        return plant, disease

    return name.replace("_", " "), ""

# Homepage
HTML = """

<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AgroVision | Plant Disease Detection</title>

    <style>
        * {
            box-sizing: border-box;
        }

        body {
            font-family: Arial, sans-serif;
            background: #f0f5ed;
            margin: 0;
            padding: 35px 15px;
            color: #26352a;
        }

        .container {
            background: white;
            max-width: 760px;
            margin: auto;
            padding: 35px;
            border-radius: 18px;
            box-shadow: 0 5px 25px rgba(0,0,0,0.08);
            text-align: center;
        }

        h1 {
            color: #28633a;
            font-size: 36px;
            margin-bottom: 10px;
        }

        .subtitle {
            color: #526354;
            margin-bottom: 25px;
        }

        .upload-box {
            background: #f5f9f3;
            border: 2px dashed #8aaf8c;
            border-radius: 12px;
            padding: 25px;
            margin: 25px 0;
        }

        input[type="file"] {
            max-width: 100%;
            padding: 10px;
        }

        button {
            background: #28633a;
            color: white;
            border: none;
            padding: 13px 30px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 15px;
            font-weight: bold;
            margin: 8px;
        }

        button:hover {
            background: #194b29;
        }

        .clear-button {
            background: #718477;
        }

        .preview img {
            max-width: 100%;
            max-height: 300px;
            object-fit: contain;
            margin-top: 20px;
            border-radius: 12px;
        }

        .result {
            background: #edf7eb;
            border: 1px solid #d5e8d2;
            padding: 25px;
            margin-top: 30px;
            border-radius: 14px;
        }

        .result h2 {
            color: #28633a;
        }

        .disease-name {
            font-size: 22px;
            font-weight: bold;
            color: #245b34;
        }

        .confidence-bar {
            background: #d4e4d1;
            height: 12px;
            border-radius: 20px;
            overflow: hidden;
            margin: 15px 0;
        }

        .confidence-fill {
            background: #38834b;
            height: 100%;
            border-radius: 20px;
        }

        .error {
            color: #b42318;
            background: #fff0ef;
            padding: 12px;
            border-radius: 8px;
        }

        footer {
            margin-top: 30px;
            color: #778278;
            font-size: 13px;
        }

        @media (max-width: 600px) {
            .container {
                padding: 22px 15px;
            }

            h1 {
                font-size: 28px;
            }
        }
    </style>
</head>

<body>
    <div class="container">

        <h1>🌿 AgroVision</h1>

        <h3>AI-Powered Plant Disease Detection</h3>

        <p class="subtitle">
            Identify plant diseases using deep learning.
            Upload a leaf image to get started.
        </p>

        <div class="upload-box">
            <h3>Upload Plant Leaf Image</h3>

            <form method="POST" enctype="multipart/form-data">

                <input type="file"
                       name="file"
                       accept=".jpg,.jpeg,.png"
                       required>

                <br>

                <button type="submit">
                    Detect Disease
                </button>

                <button type="reset" class="clear-button">
                    Clear Selection
                </button>

            </form>
        </div>

        {% if image_url %}
            <div class="preview">
                <h3>Uploaded Leaf Image</h3>
                <img src="{{ image_url }}" alt="Uploaded plant leaf">
            </div>
        {% endif %}

        {% if prediction %}
            <div class="result">

                <h2>🌱 Prediction Result</h2>

                <p class="disease-name">
                    {{ plant }} – {{ disease }}
                </p>

                <p>
                    <strong>Plant:</strong> {{ plant }}
                </p>

                <p>
                    <strong>Disease:</strong> {{ disease }}
                </p>

                <h3>Confidence: {{ confidence }}%</h3>

                <div class="confidence-bar">
                    <div class="confidence-fill"
                         style="width: {{ confidence }}%;">
                    </div>
                </div>

                <p>
                    Prediction generated using the
                    AgroVision deep learning model.
                </p>

            </div>
        {% endif %}

        {% if error %}
            <p class="error">{{ error }}</p>
        {% endif %}

        <footer>
            AgroVision | Plant Disease Detection System
        </footer>

    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    plant = None
    disease = None
    confidence = None
    image_url = None
    error = None

    if request.method == "POST":

        if "file" not in request.files:
            error = "Please select an image."

        else:
            file = request.files["file"]

            if file.filename == "":
                error = "No image selected."

            elif not allowed_file(file.filename):
                error = "Upload a JPG, JPEG or PNG image."

            else:
                try:
                    filename = secure_filename(file.filename)

                    file_path = os.path.join(
                        app.config["UPLOAD_FOLDER"],
                        filename
                    )

                    file.save(file_path)

                    image_array = preprocess_image(file_path)

                    probabilities = model(
                    image_array,
                    training=False
                    ).numpy()[0]

                    predicted_index = int(np.argmax(probabilities))

                    if predicted_index >= len(class_names):
                        raise ValueError(
                            "Model output and class names do not match."
                        )

                    prediction = class_names[predicted_index]

                    plant, disease = format_disease(prediction)

                    confidence = round(
                        float(probabilities[predicted_index]) * 100,
                        2
                    )

                    image_url = "/static/uploads/" + filename

                except Exception as e:
                    error = f"Prediction failed: {str(e)}"

    return render_template_string(
        HTML,
        prediction=prediction,
        plant=plant,
        disease=disease,
        confidence=confidence,
        image_url=image_url,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)
