# AgriSmart AI - Major Project Prototype

## 1. Requirements
- Mac with Python 3.10 or 3.11 recommended
- Internet for installing packages
- A terminal

## 2. Setup
Open Terminal, move into this folder, then run:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

A browser tab should open with the AgriSmart AI website.

## 3. Current mode
Without a trained model, the app runs in clearly labelled DEMO MODE. It can upload and display a leaf image and show a manually selected sample scenario with general recommendations. This is NOT automatic AI disease detection.

## 4. Enable real model predictions
Place these two files in this same folder:
- `model.keras` - a trained Keras image classifier
- `class_names.json` - JSON list of class labels in exactly the same output order as the model

The current app resizes images to 224x224 and scales pixel values to [0,1]. The model must have been trained with compatible preprocessing and output ordering. If your model uses a different preprocessing pipeline, update the app accordingly.

Example class_names.json:
```json
["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"]
```

Do not report validation accuracy as test accuracy. Only state measured results from your own evaluation.
