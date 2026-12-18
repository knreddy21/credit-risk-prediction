import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

MODEL_NAMES = [
    "Logistic Regression", "Random Forest", "XGBoost",
    "Gradient Boosting", "SVM", "KNN"
]

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=10))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ], remainder="drop"), numeric, categorical

def build_estimators():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=180, min_samples_leaf=1, n_jobs=-1,
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.08, max_depth=3,
            random_state=42
        ),
        # LinearSVC is the scalable linear SVM implementation for this dataset size.
        "SVM": CalibratedClassifierCV(
            estimator=LinearSVC(random_state=42, max_iter=5000), cv=3
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, weights="uniform", n_jobs=-1)
    }
