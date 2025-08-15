# train_model.py
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

def create_synthetic_data(n_samples=5000):
    # Features that mimic common risk inputs: age, bmi, blood_pressure, glucose, cholesterol, heart_rate
    X, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=5,
        n_redundant=0,
        n_classes=2,
        weights=[0.65, 0.35],
        class_sep=1.0,
        random_state=42
    )
    df = pd.DataFrame(X, columns=[
        "age_scaled", "bmi_scaled", "blood_pressure_scaled",
        "glucose_scaled", "cholesterol_scaled", "heart_rate_scaled"
    ])
    # Map scaled features to realistic ranges for UI convenience
    df["age"] = (df["age_scaled"] * 12) + 50          # roughly 14-86
    df["bmi"] = (df["bmi_scaled"] * 5) + 25           # roughly 10-40
    df["blood_pressure"] = (df["blood_pressure_scaled"] * 10) + 120
    df["glucose"] = (df["glucose_scaled"] * 20) + 100
    df["cholesterol"] = (df["cholesterol_scaled"] * 30) + 180
    df["heart_rate"] = (df["heart_rate_scaled"] * 8) + 70

    X_real = df[["age","bmi","blood_pressure","glucose","cholesterol","heart_rate"]].values
    return X_real, y

def train_save_model():
    X, y = create_synthetic_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train_s, y_train)

    preds = clf.predict(X_test_s)
    probs = clf.predict_proba(X_test_s)[:,1]
    print("Classification report:")
    print(classification_report(y_test, preds))
    try:
        auc = roc_auc_score(y_test, probs)
        print(f"ROC-AUC: {auc:.4f}")
    except Exception:
        pass

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved model to {MODEL_PATH} and scaler to {SCALER_PATH}")

if __name__ == "__main__":
    train_save_model()
