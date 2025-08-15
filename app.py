# app.py
from flask import Flask, request, render_template, jsonify
import joblib, os

app = Flask(__name__, template_folder="templates", static_folder="static")
MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

# load model if available
clf = scaler = None
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    clf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

def predict_from_features(features):
    # features: [age, bmi, bp, glucose, cholesterol, hr]
    if clf is not None and scaler is not None:
        Xs = scaler.transform([features])
        prob = float(clf.predict_proba(Xs)[0,1])
    else:
        # fallback simple heuristic (only for demo)
        s = sum(features)
        prob = max(0.0, min(1.0, (s - 300) / 200))
    label = int(prob >= 0.5)
    return prob, label

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_form():
    try:
        age = float(request.form.get("age", 50))
        bmi = float(request.form.get("bmi", 25))
        bp = float(request.form.get("bp", 120))
        glucose = float(request.form.get("glucose", 100))
        cholesterol = float(request.form.get("cholesterol", 180))
        hr = float(request.form.get("hr", 70))
    except Exception as e:
        return render_template("index.html", error="Invalid input")

    prob, label = predict_from_features([age, bmi, bp, glucose, cholesterol, hr])
    result = {"risk_probability": round(prob, 3), "risk_label": label, "interpretation": "High risk" if label==1 else "Low/Moderate risk"}
    return render_template("index.html", result=result)

# JSON API (optional)
@app.route("/api/predict", methods=["POST"])
def predict_api():
    data = request.get_json() or request.form
    try:
        features = [float(data.get(k)) for k in ("age","bmi","bp","glucose","cholesterol","hr")]
    except Exception:
        return jsonify({"error":"invalid input"}), 400
    prob, label = predict_from_features(features)
    return jsonify({"risk_probability": prob, "risk_label": label, "interpretation": "High risk" if label==1 else "Low/Moderate risk"})

if __name__ == "__main__":
    print("Routes:")
    for r in app.url_map.iter_rules():
        print(r)
    app.run(debug=True)
