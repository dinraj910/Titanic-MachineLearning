from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model and scaler (ensure these files are present)
MODEL_PATH = "titanic_model.pkl"
SCALER_PATH = "scaler.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        "titanic_model.pkl and/or scaler.pkl not found. Place them in the project directory."
    )

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# Expected dummies/feature order used during training
EXPECTED_COLUMNS = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Sex_male",    # from get_dummies(drop_first=True) on Sex
    "Embarked_Q",  # from get_dummies(drop_first=True) on Embarked (C, Q, S) -> dropped C
    "Embarked_S"
]

@app.route("/")
def home():
    return render_template("index.html")

def preprocess_input(form):
    """
    Build a DataFrame from form values, apply one-hot encoding
    consistent with how the training dataset was processed, then scale.
    """
    # parse inputs
    try:
        pclass = int(form.get("pclass", 3))
        sex = form.get("sex", "male").lower()        # 'male' or 'female'
        age = float(form.get("age", 30))
        sibsp = int(form.get("sibsp", 0))
        parch = int(form.get("parch", 0))
        fare = float(form.get("fare", 32.0))
        embarked = form.get("embarked", "S").upper() # 'C', 'Q', or 'S'
    except Exception as e:
        raise ValueError("Invalid input values: " + str(e))

    # create DataFrame with the original columns before get_dummies
    base = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    # one-hot encode consistent with training: get_dummies with drop_first=True
    X = pd.get_dummies(base, columns=["Sex", "Embarked"], drop_first=True)

    # Ensure all expected columns exist (add missing ones with 0)
    for col in EXPECTED_COLUMNS:
        if col not in X.columns:
            X[col] = 0

    # Keep exactly expected columns in the same order
    X = X[EXPECTED_COLUMNS]

    # scale using loaded scaler
    X_scaled = scaler.transform(X)

    return X_scaled

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        try:
            X_scaled = preprocess_input(request.form)
        except ValueError as e:
            return render_template("index.html", error=str(e))

        # predict probability and class
        pred_class = model.predict(X_scaled)[0]
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_scaled)[0]
            # probability of survival (class 1)
            survive_prob = float(prob[1])
        else:
            survive_prob = None

        result_text = "Survived" if pred_class == 1 else "Did not survive"
        prob_text = f" (Survival probability: {survive_prob:.2f})" if survive_prob is not None else ""

        return render_template("index.html",
                               prediction_text=f"Prediction: {result_text}{prob_text}",
                               input_values=request.form)
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
