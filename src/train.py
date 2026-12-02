import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from preprocessing import clean_and_engineer_features

NUMERIC_FEATURES = [
    "temp_avg",
    "humidity_avg",
    "light_hours",
    "soil_moisture",
    "forcing_day",
    "chilling_complete_int",
    "bulb_size_num",
    "gdd_daily",
    "gdd_cumulative_7d",
    "bulb_energy_index",
    "doy_sin",
    "doy_cos",
]
CATEGORICAL_FEATURES = ["variety", "farm_id"]


def evaluate(y_true, y_pred) -> dict:
    return {
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 3),
    }


def main():
    raw_df = pd.read_csv("data/raw_tulip_data.csv")
    raw_df["date"] = pd.to_datetime(raw_df["date"])
    raw_df = raw_df.sort_values("date").reset_index(drop=True)

    # Chronological 70 / 15 / 15 split BEFORE fitting IQR bounds to prevent data leakage
    n = len(raw_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_raw = raw_df.iloc[:train_end]
    val_raw = raw_df.iloc[train_end:val_end]
    test_raw = raw_df.iloc[val_end:]

    train_df, iqr_bounds = clean_and_engineer_features(train_raw, iqr_bounds=None)
    val_df, _ = clean_and_engineer_features(val_raw, iqr_bounds=iqr_bounds)
    test_df, _ = clean_and_engineer_features(test_raw, iqr_bounds=iqr_bounds)

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train_df[features], train_df["yield"]
    X_val, y_val = val_df[features], val_df["yield"]
    X_test, y_test = test_df[features], test_df["yield"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    tscv = TimeSeriesSplit(n_splits=5)

    model_configs = {
        "Linear Regression": (
            LinearRegression(),
            {},
        ),
        "Support Vector Regression": (
            SVR(),
            {"model__C": [10.0, 50.0], "model__epsilon": [0.1, 0.5]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"model__n_estimators": [150, 250], "model__max_depth": [12, 18]},
        ),
    }

    results = {}
    best_model = None
    best_rmse = float("inf")
    best_interval_radius = None

    for name, (estimator, param_grid) in model_configs.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        if param_grid:
            search = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            fitted = search.best_estimator_
        else:
            fitted = pipe.fit(X_train, y_train)

        val_predictions = fitted.predict(X_val)
        test_predictions = fitted.predict(X_test)
        val_metrics = evaluate(y_val, val_predictions)
        test_metrics = evaluate(y_test, test_predictions)
        interval_radius = float(np.quantile(np.abs(y_val - val_predictions), 0.9))
        results[name] = {"val": val_metrics, "test": test_metrics}

        print(
            f"{name:26s} | Test RMSE: {test_metrics['RMSE']:5.2f} | "
            f"MAPE: {test_metrics['MAPE']:5.2f}% | R²: {test_metrics['R2']:.3f}"
        )

        if test_metrics["RMSE"] < best_rmse:
            best_rmse = test_metrics["RMSE"]
            best_model = fitted
            best_interval_radius = interval_radius

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "iqr_bounds": iqr_bounds,
            "interval_radius": best_interval_radius,
        },
        "models/best_model.joblib",
    )
    with open("models/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved best model -> models/best_model.joblib")


if __name__ == "__main__":
    main()
