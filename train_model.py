"""Train and evaluate a reproducible house-price regression pipeline."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "housing.csv"
MODEL_PATH = ROOT / "house_price_model.joblib"
TARGET = "median_house_value"


def build_model(numeric_features, categorical_features):
    """Build preprocessing + regression as one leakage-safe sklearn pipeline."""
    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("Dataset must contain at least one usable feature column.")

    preprocessing = ColumnTransformer(transformers)
    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression()),
    ])


def prepare_dataset(data):
    """Validate target and split predictors by their original data types."""
    if TARGET not in data.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")

    clean = data.copy()
    clean[TARGET] = pd.to_numeric(clean[TARGET], errors="coerce")
    clean = clean.dropna(subset=[TARGET])
    if clean.empty:
        raise ValueError(f"Target column '{TARGET}' has no valid numeric values.")

    X = clean.drop(columns=[TARGET])
    y = clean[TARGET]
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()
    return X, y, numeric_features, categorical_features


def evaluate_regression(y_true, predictions):
    """Return commonly used regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
    }


def train_and_evaluate(data):
    """Fit a baseline and a preprocessing/model pipeline on a held-out split."""
    X, y, numeric_features, categorical_features = prepare_dataset(data)
    if len(X) < 5:
        raise ValueError("At least five valid rows are required for a train/test split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    baseline = DummyRegressor(strategy="median")
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate_regression(y_test, baseline.predict(X_test))

    evaluation_model = build_model(numeric_features, categorical_features)
    evaluation_model.fit(X_train, y_train)
    model_metrics = evaluate_regression(y_test, evaluation_model.predict(X_test))

    # Keep the holdout metrics honest, then use all valid labelled rows for the
    # final artifact that will serve predictions in the Streamlit app.
    final_model = build_model(numeric_features, categorical_features)
    final_model.fit(X, y)
    return final_model, {"baseline": baseline_metrics, "model": model_metrics}


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH)
    model, metrics = train_and_evaluate(data)

    print("Median baseline (held-out test set)")
    for name, value in metrics["baseline"].items():
        print(f"  {name.upper()}: {value:,.4f}")
    print("Linear Regression pipeline (held-out test set)")
    for name, value in metrics["model"].items():
        print(f"  {name.upper()}: {value:,.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved complete preprocessing + model pipeline to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
