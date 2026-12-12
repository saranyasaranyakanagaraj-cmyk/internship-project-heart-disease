# Heart Disease Prediction - Flask + Bootstrap 5

This project uses the K-Nearest Neighbors (KNN) method from the supplied
`ml_heart_disease.py` approach: an 80/20 train-test split, `StandardScaler`,
and `KNeighborsClassifier(n_neighbors=5)`.

## 1. Project files

```text
heart_disease_flask_app/
│── app.py
│── heart.csv              # Add your dataset here
│── requirements.txt
│── templates/
│   └── index.html
└── README.md
```

## 2. Add the dataset

Copy `heart.csv` into the same folder as `app.py`.

The app uses a column named `target` as the prediction target. If there is
no `target` column, it uses the last column. All other columns are used as
input features. The app builds the form from those feature columns.

The common UCI heart dataset has these 13 features:
`age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak,
slope, ca, thal`, and a `target` column.

## 3. Install packages

Open a terminal in this project folder and run:

```bash
python -m pip install -r requirements.txt
```

## 4. Run the Flask application

```bash
python app.py
```

Open the local address printed in the terminal, usually:

```text
http://127.0.0.1:5000/
```

## Notes

- The app trains the KNN model when it starts.
- It drops rows containing missing values before training.
- Input values must use the same coding and units as the dataset.
- The prediction is a machine-learning demonstration, not a medical diagnosis.
- If your dataset uses different target labels, the app displays the predicted
  class rather than assuming the meaning of the labels.

<img width="1260" height="681" alt="image" src="https://github.com/user-attachments/assets/86ea2494-e29c-4773-81bd-dd7bbdc3e9c8" />
