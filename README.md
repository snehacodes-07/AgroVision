# 🌿 AgroVision – AI-Powered Plant Disease Detection

AgroVision is a deep-learning-based web application that identifies plant diseases from leaf images. Users can upload an image of a plant leaf and receive a predicted plant name, disease classification, and prediction confidence.

The project uses **MobileNetV2 transfer learning** and a **Flask** web application to make plant disease detection accessible through a simple interface.

## 🚀 Live Demo

**[Visit AgroVision](https://agrovision-b4my.onrender.com)**

## ✨ Features

- **Image Upload:** Upload plant leaf images in JPG, JPEG, or PNG format.
- **AI-Based Detection:** Predict plant diseases using a trained deep learning model.
- **38 Classification Classes:** Supports 38 plant and disease categories.
- **Prediction Confidence:** Displays the model's confidence percentage.
- **Image Preview:** View the uploaded leaf image alongside the prediction.
- **Web Interface:** Simple and user-friendly interface built with Flask and HTML/CSS.
- **Online Deployment:** Accessible through a publicly hosted web application.

## 🧠 Model & Approach

AgroVision uses **MobileNetV2**, a convolutional neural network architecture, with transfer learning for image classification.

The model was trained and evaluated using a plant disease image dataset in Google Colab.

**Prediction workflow:**

1. User uploads a plant leaf image.
2. The image is converted to RGB format.
3. The image is resized to 224 × 224 pixels.
4. The trained model processes the image.
5. The predicted class is identified.
6. The application displays the plant name, disease, and confidence score.

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | MobileNetV2 |
| Image Processing | NumPy, Pillow |
| Backend | Flask |
| Frontend | HTML, CSS |
| Model Training | Google Colab |
| Version Control | Git, GitHub |
| Deployment | Render, Gunicorn |

## 📁 Project Structure

```text
AgroVision/
│
├── app.py
├── AgroVision_Final_Model.keras
├── AgroVision_Class_Names.json
├── requirements.txt
├── Procfile
├── README.md
├── .python-version
├── .gitignore
│
└── static/
    └── uploads/
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/snehacodes-07/AgroVision.git
```

### 2. Navigate to the project directory

```bash
cd AgroVision
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000/
```

## 📦 Model Files

The repository includes:

- `AgroVision_Final_Model.keras` – Trained deep learning model.
- `AgroVision_Class_Names.json` – Class labels used to map predictions to plant disease categories.

## 🌐 Deployment

AgroVision is deployed on **Render** using Gunicorn as the WSGI server.

The application automatically deploys from the GitHub repository.

**Live URL:** https://agrovision-b4my.onrender.com

*Note: The free hosting instance may take some time to respond after periods of inactivity.*

## 🔮 Future Improvements

- Add detailed disease descriptions and prevention suggestions.
- Improve prediction speed and model efficiency.
- Expand the dataset to support additional plant species.
- Enhance the user interface and mobile responsiveness.
- Add downloadable prediction reports.

## 👩‍💻 Developer

**Sneha**  
B.Tech Computer Science and Engineering  
Cloud Computing Track

- **GitHub:** [snehacodes-07](https://github.com/snehacodes-07)
- **Project Repository:** [AgroVision](https://github.com/snehacodes-07/AgroVision)
- **Live Application:** [AgroVision Web App](https://agrovision-b4my.onrender.com)

---

*AgroVision – Using Artificial Intelligence to support smarter plant health monitoring.* 🌱
