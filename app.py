from flask import Flask, request, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
# Using absolute paths or relative to execution? 
# Best to use relative to this file's location to be safe
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'breast_cancer_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'model', 'scaler.pkl')

model = None
scaler = None

def load_assets():
    global model, scaler
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model and Scaler loaded successfully.")
    except Exception as e:
        print(f"Error loading model/scaler: {e}")
        # We don't exit here so the app can at least start and show an error if visited

load_assets()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model, scaler
    if not model or not scaler:
        # Try loading again if it failed simply because they didn't exist yet
        load_assets()
        if not model or not scaler:
            return render_template('index.html', prediction_text="Error: Model not loaded. Please ensure the model is trained.")

    try:
        # Extract features from form
        # Features: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # Scale features
        final_features = scaler.transform([features])
        
        # Predict
        prediction = model.predict(final_features)
        
        # Output
        # 0 = Malignant, 1 = Benign
        result = 'Benign' if prediction[0] == 1 else 'Malignant'
        result_class = 'benign' if prediction[0] == 1 else 'malignant'
        
        return render_template('index.html', prediction_text=f'Prediction: {result}', result_class=result_class)
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}', result_class='error')

if __name__ == "__main__":
    app.run(debug=True, port=8080)
