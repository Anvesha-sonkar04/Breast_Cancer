# Breast Cancer Detection Using Deep Learning

## Overview
A machine learning and web application project focused on breast cancer classification using medical diagnostic data. The objective is to classify tumors as **Benign** or **Malignant** using a neural network built on the 30 cell-nucleus features of the Breast Cancer Wisconsin (Diagnostic) dataset.

## Dataset
Uses the Breast Cancer Wisconsin (Diagnostic) dataset (569 samples, 30 numeric features):
- Available through Scikit-learn (`sklearn.datasets.load_breast_cancer()`) in `BreastCancerDLipynb.ipynb`
- Included locally at `data/breast-cancer.csv` for the web application

## Technologies Used
- Python, NumPy, Pandas, Matplotlib, Scikit-learn, Joblib
- TensorFlow / Keras (in Google Colab notebook)
- Flask & Gunicorn (web backend)
- HTML / CSS / JavaScript (responsive frontend, no external CDN required)

## Project Structure
```text
├── BreastCancerDLipynb.ipynb     # Original Google Colab deep learning notebook
├── app.py                        # Flask server & prediction API
├── train_model.py                # Reproducible training script (30 -> 20 ReLU -> 2 MLP)
├── data/breast-cancer.csv        # Diagnostic dataset (569 rows, 30 features)
├── model/
│   ├── breast_cancer_model.joblib
│   └── model_meta.json           # Feature stats, metrics, loss curve & test samples
├── templates/index.html          # Web frontend
├── static/style.css              # Styling
├── static/app.js                 # Frontend interactivity & charts
├── requirements.txt              # Python dependencies
├── Procfile                      # Gunicorn start command for cloud hosts
├── render.yaml                   # Render one-click Blueprint config
└── start_app.bat                 # Windows localhost launcher
```

## Web App Features
- **Paste CSV Values:** Paste 30 comma-separated numbers or a Python tuple `(17.99, 10.38, ...)` straight from Colab with live `30 / 30` validation.
- **Guided 30-Feature Form:** Grouped into **Mean**, **Standard Error**, and **Worst / Largest** sections with min–max range hints and a *Fill medians* helper.
- **Batch CSV Upload:** Score an entire CSV file (including `data/breast-cancer.csv`) and download predictions as CSV.
- **Quick Test Samples:** One-click held-out **Malignant**, **Benign**, and **Borderline** cases.
- **Model Insights:** Class probabilities, top feature deviation signals, confusion matrix, ROC-AUC (`0.9945`), test accuracy (`95.61%`), and training loss curve.

## Running Locally

### Option 1: Web App (Flask)
Install dependencies (if needed) and start the server:
```bash
pip install -r requirements.txt
python app.py
```
Then open **http://localhost:5000** in your browser. On Windows, you can also double-click `start_app.bat`.

To retrain the model artifacts from `data/breast-cancer.csv`:
```bash
python train_model.py
```

### Option 2: Google Colab Notebook
Open `BreastCancerDLipynb.ipynb` in Google Colab and execute the notebook cells sequentially.

## Model Performance
Both the Colab Keras model and the local `scikit-learn` `MLPClassifier` mirror the same `Input(30) → Dense(20, ReLU) → Output(2)` architecture with `Adam` and `StandardScaler` on the same `80/20` split (`random_state=2`):

| Metric | Colab (Keras) | Web App (`MLPClassifier`) |
| :--- | :--- | :--- |
| Test Accuracy | `95.61%` | `95.61%` |
| Test Log Loss | `0.1174` | `0.1165` |
| ROC-AUC | — | `0.9945` |
| Malignant Recall | — | `97.78%` (`44/45`) |

## Deploying to Render
This repo includes `Procfile`, `render.yaml`, and `gunicorn` in `requirements.txt`:
1. Push/merge this branch to GitHub.
2. On [Render](https://render.com), select **New → Web Service** (or **Blueprint** to auto-read `render.yaml`).
3. Build command: `pip install -r requirements.txt` · Start command: `gunicorn app:app`.

## Disclaimer
This project is intended for educational and research purposes only. It is not a clinically validated diagnostic system and should not be used for medical decisions.
