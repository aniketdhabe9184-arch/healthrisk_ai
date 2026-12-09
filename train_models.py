"""Train separate diabetes and hypertension classifiers from the supplied CSV."""
from pathlib import Path
import json
import argparse
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

CATEGORICAL = ["gender", "smoking_history"]
COMMON_NUMERIC = ["age", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]
DIABETES_FEATURES = ["gender", "age", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]
HYPERTENSION_FEATURES = ["gender", "age", "diabetes", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]
TARGETS = {"diabetes": DIABETES_FEATURES, "hypertension": HYPERTENSION_FEATURES}

def build_pipeline(features):
    categorical = [c for c in features if c in CATEGORICAL]
    numeric = [c for c in features if c not in CATEGORICAL]
    prep = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numeric)
    ])
    model = XGBClassifier(
        n_estimators=350, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    return Pipeline([("preprocessor", prep), ("classifier", model)])

def main(csv_path):
    df = pd.read_csv(csv_path)
    required = set(DIABETES_FEATURES + ["diabetes", "hypertension"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Keep only required fields and normalize basic data types.
    df = df[list(required)].copy()
    for col in ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level",
                "blood_glucose_level", "diabetes"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["gender"] = df["gender"].astype("string").str.strip().str.lower()
    df["smoking_history"] = df["smoking_history"].astype("string").str.strip().str.lower()
    df = df.drop_duplicates()
    df = df.dropna(subset=["diabetes", "hypertension"])
    for target in ["diabetes", "hypertension"]:
        values = set(df[target].dropna().unique())
        if not values.issubset({0, 1}):
            raise ValueError(f"{target} must be encoded as 0/1. Found: {sorted(values)}")

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    reports = {}

    for target, features in TARGETS.items():
        data = df.dropna(subset=[target]).copy()
        X, y = data[features], data[target].astype(int)
        if y.nunique() != 2:
            raise ValueError(f"{target} must contain both classes 0 and 1.")
        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.2, random_state=43, stratify=y_train_full
        )
        pipeline = build_pipeline(features)
        # Compensate for class imbalance during fitting; tune the decision threshold
        # on validation data only, then evaluate once on the untouched test split.
        if target == "hypertension":
            pipeline.set_params(classifier__scale_pos_weight=float((y_train == 0).sum() / (y_train == 1).sum()))
        pipeline.fit(X_train, y_train)
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        from sklearn.metrics import precision_recall_curve
        precision_vals, recall_vals, thresholds = precision_recall_curve(y_val, val_prob)
        if len(thresholds):
            f1_vals = (2 * precision_vals[:-1] * recall_vals[:-1]) / (precision_vals[:-1] + recall_vals[:-1] + 1e-12)
            threshold = float(thresholds[int(f1_vals.argmax())])
        else:
            threshold = 0.5
        prob = pipeline.predict_proba(X_test)[:, 1]
        pred = (prob >= threshold).astype(int)
        report = {
            "target": target,
            "decision_threshold": threshold,
            "threshold_selection": "Maximum F1 on internal validation split",
            "rows_used": int(len(data)),
            "features": features,
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)) if y_test.nunique() == 2 else None,
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
        }
        joblib.dump(pipeline, MODEL_DIR / f"{target}_pipeline.joblib")
        reports[target] = report
        print(f"\n{target.upper()} holdout metrics")
        for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            print(f"{metric}: {report[metric]:.4f}" if report[metric] is not None else f"{metric}: N/A")

    with open(REPORT_DIR / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    print("\nSaved pipelines to models/ and evaluation to reports/evaluation.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to diabetes_prediction_dataset.csv")
    args = parser.parse_args()
    main(args.data)
