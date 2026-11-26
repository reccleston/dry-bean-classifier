"""Train the bean classifier used by the Streamlit app and save it to models/.

Run:  python train.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 1
DATA = Path("data/Dry_Bean_Dataset.csv")
MODEL_DIR = Path("models")


def load_beans(path=DATA):
    # utf-8-sig strips the byte-order mark at the start of the CSV
    return pd.read_csv(path, encoding="utf-8-sig")


def main():
    beans = load_beans()
    X = beans.drop(columns="Class")
    y = beans["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=SEED, stratify=y
    )

    # Same model as the best SVM in the notebook (SVC is one-vs-one internally).
    # Calibration turns the SVM's scores into probabilities so the app can show a
    # confidence for every class (replaces SVC(probability=True), deprecated in sklearn 1.9).
    model = make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(SVC(kernel="linear"), ensemble=False),
    )
    model.fit(X_train, y_train)
    yhat = model.predict(X_test)

    classes = list(model.classes_)
    metrics = {
        "accuracy": accuracy_score(y_test, yhat),
        "classes": classes,
        "report": classification_report(y_test, yhat, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, yhat, labels=classes).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        # row numbers of the held-out beans, so the app can pick only beans the model never saw
        "test_index": [int(i) for i in X_test.index],
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "bean_svm.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Saved model to {MODEL_DIR}/  (test accuracy {metrics['accuracy']:.3f})")


if __name__ == "__main__":
    main()
