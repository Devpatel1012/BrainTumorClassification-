# 🧠 Brain Tumor Classification using Deep Learning



---

## 🚀 Overview

This project is a web application that utilizes a **Deep Learning model** to classify **Brain MRI scans** for the presence of a **Brain Tumor**. The core of the application is a **Convolutional Neural Network (CNN)** trained to distinguish between different categories, typically including **No Tumor** and various tumor types like **Glioma**, **Meningioma**, and **Pituitary Tumor**.

The application is deployed for public access, making it a quick and accessible tool for preliminary image analysis.

### 🔗 Quick Links
| Resource | URL |
| :--- | :--- |
| **Live Web App** (Deployed on Render) | [https://brainscan-ai-z9ur.onrender.com/](https://brainscan-ai-z9ur.onrender.com/) |
| **GitHub Repository** | [https://github.com/Devpatel1012/BrainTumorClassification-](https://github.com/Devpatel1012/BrainTumorClassification-) |

---

## ✨ Features

* **Image Upload:** Seamless interface for uploading MRI brain scans (e.g., JPG, PNG format).
* **Deep Learning Classification:** Uses a trained **TensorFlow/Keras CNN model** for fast and accurate tumor type prediction.
* **User-friendly Interface:** Simple and intuitive web design built with Flask and HTML/CSS/JS.

---

## 🛠️ Technologies Used

The project is built using a modern MLOps stack for web deployment.

| Category | Technology | Description |
| :--- | :--- | :--- |
| **Core Language** | **Python** | The primary programming language. |
| **Web Framework** | **Flask** | Lightweight server-side framework for handling web requests. |
| **Deep Learning** | **TensorFlow / Keras** | Used for building, training, and loading the CNN model. |
| **Data Handling** | **NumPy, Pillow (PIL)** | For numerical operations and image processing. |
| **Deployment** | **Render** | Cloud platform used for hosting and continuous deployment. |

---

## ⚙️ Installation and Setup (Local)

Follow these steps to run the project on your local machine.

### Prerequisites

* **Python 3.7+**
* **pip** (Python package installer)

### 1. Clone the repository
git clone [https://github.com/Devpatel1012/BrainTumorClassification-.git](https://github.com/Devpatel1012/BrainTumorClassification-.git)


### 2. Create and Activate a Virtual Environment (Recommended)
  # On macOS/Linux
  python3 -m venv venv
  source venv/bin/activate
  
  # On Windows
  python -m venv venv
  venv\Scripts\activate
  
### 3. Install Dependencies

Install all the required Python libraries (assuming a requirements.txt file exists):
pip install -r requirements.txt

### 4. Run the Application
Start the Flask server:
python app.py  # Adjust 'app.py' if your main file has a different name

The application will start running at http://127.0.0.1:5000/. Open this URL in your web browser.

### 5. Run the new frontend (optional)
A Next.js interface lives in `frontend/`. Keep the Flask server running, then in a second terminal:

    cd frontend
    npm install
    npm run dev

Open http://localhost:3000. The original page still works at http://127.0.0.1:5000/.

### 💡 Usage
On the Deployed Application
Navigate to the live application: https://brainscan-ai-z9ur.onrender.com/

Click "Choose File" to upload an MRI image of a brain scan.

Click the "Predict" button.

The result will be displayed, indicating the classified tumor type or if no tumor was detected.

### 🧑‍💻 Author
Dev Delvadiya

GitHub: @Devpatel1012
