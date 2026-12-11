import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

app = Flask(__name__)

DATASET_PATH = os.path.join(os.path.dirname(__file__), "heart.csv")
MODEL = None
FEATURES = []
ACCURACY = None
TARGET_COLUMN = None

# Common heart.csv column names and beginner-friendly labels.
FIELD_LABELS = {
    "age": "Age",
    "sex": "Sex (1 = male, 0 = female)",
    "cp": "Chest pain type (0–3)",
    "trestbps": "Resting blood pressure",
    "chol": "Serum cholesterol",
    "fbs": "Fasting blood sugar (1 = true, 0 = false)",
    "restecg": "Resting ECG result (0–2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (1 = yes, 0 = no)",
    "oldpeak": "ST depression (oldpeak)",
    "slope": "Slope of peak exercise ST segment (0–2)",
    "ca": "Number of major vessels (0–4)",
    "thal": "Thalassemia (dataset code)",
}

FIELD_HELP = {
    "sex": "Enter the numeric code used in your dataset.",
    "cp": "Use the category code in your dataset (usually 0 to 3).",
    "fbs": "Use 1 for true and 0 for false.",
    "restecg": "Use the category code in your dataset.",
    "exang": "Use 1 for yes and 0 for no.",
    "slope": "Use the category code in your dataset.",
    "ca": "Use the category code in your dataset.",
    "thal": "Use the category code in your dataset.",
}

def load_and_train():
    global MODEL, FEATURES, ACCURACY, TARGET_COLUMN

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            "heart.csv was not found. Put heart.csv in the same folder as app.py."
        )

    df = pd.read_csv(DATASET_PATH)
    if df.empty or len(df.columns) < 2:
        raise ValueError("heart.csv must contain feature columns and one target column.")

    TARGET_COLUMN = "target" if "target" in df.columns else df.columns[-1]
    df = df.dropna().copy()
    FEATURES = [col for col in df.columns if col != TARGET_COLUMN]

    if not FEATURES:
        raise ValueError("No feature columns were found in heart.csv.")

    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    y = df[TARGET_COLUMN]

    if y.nunique() < 2:
        raise ValueError("The target column must contain at least two classes.")

    # Same KNN approach as the supplied ml_heart_disease.py:
    # 80/20 split, StandardScaler, and K=5.
    stratify_values = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_values
    )

    MODEL = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5))
    ])
    MODEL.fit(X_train, y_train)
    predictions = MODEL.predict(X_test)
    ACCURACY = accuracy_score(y_test, predictions)

@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None
    submitted = {}

    if request.method == "POST":
        try:
            values = []
            for feature in FEATURES:
                raw_value = request.form.get(feature, "").strip()
                submitted[feature] = raw_value
                if raw_value == "":
                    raise ValueError(f"Please enter a value for {FIELD_LABELS.get(feature, feature)}.")
                value = float(raw_value)
                if not np.isfinite(value):
                    raise ValueError(f"Please enter a valid number for {FIELD_LABELS.get(feature, feature)}.")
                values.append(value)

            input_df = pd.DataFrame([values], columns=FEATURES)
            prediction = MODEL.predict(input_df)[0]

            # Standard UCI heart datasets commonly use 1 = disease and 0 = no disease.
            if str(prediction) == "1":
                result = {
                    "class": "positive",
                    "title": "Prediction: Heart disease class",
                    "message": "The model predicts class 1 (heart disease) for the entered values."
                }
            elif str(prediction) == "0":
                result = {
                    "class": "negative",
                    "title": "Prediction: No heart disease class",
                    "message": "The model predicts class 0 (no heart disease) for the entered values."
                }
            else:
                result = {
                    "class": "neutral",
                    "title": f"Predicted class: {prediction}",
                    "message": f"The model returned class {prediction}."
                }

        except ValueError as exc:
            error = str(exc)
        except Exception:
            error = "Unable to make a prediction. Check that the form values match the dataset format."

    fields = [
        {
            "name": feature,
            "label": FIELD_LABELS.get(feature, feature.replace("_", " ").title()),
            "help": FIELD_HELP.get(feature, "Enter the value using the same format as heart.csv."),
            "value": submitted.get(feature, "")
        }
        for feature in FEATURES
    ]

    return render_template(
        "index.html",
        fields=fields,
        error=error,
        result=result,
        accuracy=ACCURACY
    )

if __name__ == "__main__":
    try:
        load_and_train()
        print(f"Model trained successfully. Test accuracy: {ACCURACY:.2%}")
        app.run(debug=True)
    except Exception as exc:
        print(f"Application could not start: {exc}")
        print("Check that heart.csv is present and has the expected columns.")
