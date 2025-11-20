BrainScan AI – Brain Tumor Classification (VGG16, Flask, Render Deployment)

BrainScan AI is a deep-learning–powered web application that classifies brain MRI scans into four categories — Meningioma, Glioma, Pituitary Tumor, and No Tumor — using a fine-tuned VGG16 convolutional neural network.
The project includes a Flask backend for model inference and a lightweight HTML/CSS/JS frontend for real-time visualization.

🚀 Live Demo:
🔗 https://brainscan-ai-z9ur.onrender.com/

📦 GitHub Repository:
🔗 https://github.com/Devpatel1012/BrainTumorClassification-

⭐ Features

✔️ Deep learning model trained with transfer learning (VGG16)

✔️ 97% accuracy on test dataset

✔️ Clean and responsive web interface

✔️ Real-time MRI image upload & prediction

✔️ Hosted on Render for easy online access

✔️ Modular Flask API for integration into other apps

🧠 Model Details

Architecture: VGG16 (ImageNet pretrained)

Modifications: Custom dense layers + dropout

Input: MRI brain image resized to 224×224

Output Classes:

Meningioma

Glioma

Pituitary

No Tumor

Model file: brain_tumor_model.h5 (or your saved model path)

🏗️ Project Structure
BrainTumorClassification-/
│
├── static/                 # CSS, JS, images
├── templates/              # HTML templates
│   └── index.html
├── model/                  # Model weights or saved model
│   └── brain_tumor_model.h5
├── app.py                  # Flask backend
├── requirements.txt        # Dependencies
├── README.md               # Project documentation
└── ...                     # Other utils/scripts

🧪 Installation & Local Setup

Follow these steps to run the project locally:

1️⃣ Clone the repository
git clone https://github.com/Devpatel1012/BrainTumorClassification-.git
cd BrainTumorClassification-

2️⃣ Create a virtual environment
python3 -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Flask server
python app.py


The app will start at:

http://127.0.0.1:5000/

🌐 Deployment (Render)

This project is deployed on Render Free Web Service.

🔧 Render Setup Instructions

Create a new Web Service on Render

Connect your GitHub repo

Use the following settings:

Runtime: Python

Build Command:

pip install -r requirements.txt


Start Command:

gunicorn app:app


Add the model file inside the Git repo (Render requires it checked in)

Deploy and enjoy your online inference app 🎉

📸 Screenshots
🔹 Home Page

(Add screenshot here if you want later)

🔹 Prediction Result

(Add screenshot here too)

🧩 Technologies Used

Python

Flask

TensorFlow / Keras

OpenCV

NumPy

Render Cloud Hosting

HTML / CSS / JavaScript

📚 Future Improvements

Improve model accuracy with larger datasets

Add Grad-CAM heatmaps for model explainability

Add user login + patient history storage

Add support for batch upload

Convert to a full-stack dashboard using React + Flask API

🙌 Author

Dev Patel (Delvadiya Dev)
AI/ML Developer & Computer Engineering Student
📧 Feel free to connect for collabs or feedback!
