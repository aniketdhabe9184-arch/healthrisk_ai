# HealthRisk AI — Local Healthcare ML Dashboard

A local Streamlit application demonstrating separate XGBoost classification pipelines for diabetes and hypertension using the supplied `diabetes_prediction_dataset.csv`.

## Features
- Diabetes and hypertension model estimates from a patient profile
- Dataset overview and interactive charts
- Held-out evaluation metrics and confusion matrices
- CSV download of an assessment summary
- Runs locally on Windows; no cloud deployment required

## Quick start (Windows)
1. Install Python 3.10 or newer. During installation, enable **Add Python to PATH**.
2. Extract this ZIP to a folder.
3. Double-click `run_app.bat`.
4. The script creates a virtual environment, installs requirements, and starts the dashboard. Streamlit will open a browser tab, usually at `http://localhost:8501`.

The trained model files are already included, so you do not need to retrain to use the dashboard.

## Retrain models
If you replace the CSV in `data/`, double-click `train_models.bat` after running `run_app.bat` once. Or run:

```bash
python train_models.py --data data/diabetes_prediction_dataset.csv
```

This creates/updates:
- `models/diabetes_pipeline.joblib`
- `models/hypertension_pipeline.joblib`
- `reports/evaluation.json`

## Dataset
The project uses the supplied dataset with 100,000 records and these columns: `gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`, and `diabetes`.

## Important limitations
This is an educational portfolio project, not a medical device or clinical decision-support system. It is not validated for diagnosis, screening, treatment, or clinical use. Model probabilities are not calibrated clinical risk scores. The dataset may not represent other populations. In particular, the hypertension model has limited precision on the held-out test split; see `reports/evaluation.json` and the dashboard's Model performance page. Do not use these outputs to make healthcare decisions.

## Project structure
```text
healthrisk_ai/
├── app.py
├── train_models.py
├── run_app.bat
├── train_models.bat
├── requirements.txt
├── data/
│   └── diabetes_prediction_dataset.csv
├── models/
│   ├── diabetes_pipeline.joblib
│   └── hypertension_pipeline.joblib
└── reports/
    └── evaluation.json
```
