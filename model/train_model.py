import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

# 1. Load Dataset
print("Loading dataset...")
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
# target: 0 = malignant, 1 = benign (sklearn default)
# We will start by keeping it numeric for training
y = data.target

print("Available features:", data.feature_names)

# 2. Feature Selection
# User requested 5 features from the list: 
# radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, 
# compactness_mean, concavity_mean, symmetry_mean
# Mapping user names to sklearn names:
# radius_mean -> mean radius
# texture_mean -> mean texture
# perimeter_mean -> mean perimeter
# area_mean -> mean area
# smoothness_mean -> mean smoothness

selected_features = [
    'mean radius', 
    'mean texture', 
    'mean perimeter', 
    'mean area', 
    'mean smoothness'
]

print(f"Selected Features: {selected_features}")

X = df[selected_features]

# Handling missing values (Dataset is usually clean, but good practice)
if X.isnull().sum().sum() > 0:
    print("Found missing values, imputing...")
    X = X.fillna(X.mean())

# Feature Scaling (Mandatory for distance-based/gradient-based models like Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 4. Model Training (Logistic Regression)
print("Training Logistic Regression model...")
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# 5. Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Save Model and Scaler
# We need to save the scaler too because we need to scale input in the web app!
joblib.dump(model, 'breast_cancer_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel saved to 'breast_cancer_model.pkl'")
print("Scaler saved to 'scaler.pkl'")

# 7. Verification
print("Verifying reload...")
loaded_model = joblib.load('breast_cancer_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')
print("Model and Scaler loaded successfully.")
