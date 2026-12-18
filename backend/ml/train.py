import json, time, warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.base import clone
from config import DATA_PATH, MODEL_DIR, REPORT_DIR, TARGET, ID_COLUMN, RANDOM_STATE, TEST_SIZE
from ml.pipeline import build_preprocessor, build_estimators, MODEL_NAMES

warnings.filterwarnings("ignore")

def train_all(force=False):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing from dataset.")
    if df[TARGET].isna().any():
        df = df.dropna(subset=[TARGET]).copy()
    y = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Status must contain exactly binary labels 0 and 1.")
    drop_cols = [TARGET] + ([ID_COLUMN] if ID_COLUMN in df.columns else [])
    X = df.drop(columns=drop_cols)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    preprocessor, numeric, categorical = build_preprocessor(X_train)
    results = {}
    estimators = build_estimators()
    for name in MODEL_NAMES:
        model_path = MODEL_DIR / (name.lower().replace(" ", "_") + ".joblib")
        start = time.time()
        pipe = Pipeline([("preprocessor", clone(preprocessor)),
                         ("classifier", estimators[name])])
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, test_pred, labels=[0, 1]).tolist()
        results[name] = {
            "training_accuracy": float(accuracy_score(y_train, train_pred)),
            "testing_accuracy": float(accuracy_score(y_test, test_pred)),
            "precision": float(precision_score(y_test, test_pred, zero_division=0)),
            "recall": float(recall_score(y_test, test_pred, zero_division=0)),
            "f1_score": float(f1_score(y_test, test_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "accuracy_gap": float(accuracy_score(y_train, train_pred)-accuracy_score(y_test, test_pred)),
            "confusion_matrix": cm,
            "training_seconds": round(time.time()-start, 2)
        }
        joblib.dump(pipe, model_path, compress=3)
    report = {
        "dataset": {
            "filename": DATA_PATH.name, "records": int(len(df)),
            "columns": int(df.shape[1]), "input_features": int(X.shape[1]),
            "target": TARGET, "class_counts": {str(k): int(v) for k,v in y.value_counts().sort_index().items()},
            "training_records": int(len(X_train)), "testing_records": int(len(X_test)),
            "train_test_split": "80% / 20% stratified", "random_state": RANDOM_STATE,
            "numeric_features": numeric, "categorical_features": categorical,
            "feature_columns": X.columns.tolist()
        },
        "models": results,
        "label_map": {"0": "Non-default", "1": "Default"},
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    # Store feature options for UI form generation; high-cardinality options are capped.
    feature_options = {}
    for col in categorical:
        vals = X_train[col].dropna().astype(str).value_counts().head(30).index.tolist()
        feature_options[col] = vals
    (REPORT_DIR / "feature_schema.json").write_text(json.dumps({
        "numeric": numeric, "categorical": categorical,
        "options": feature_options,
        "defaults": {c: (float(X_train[c].median()) if c in numeric and X_train[c].notna().any()
                         else (str(X_train[c].mode().iloc[0]) if c in categorical and not X_train[c].mode().empty else "")) for c in X.columns}
    }, indent=2))
    return report
