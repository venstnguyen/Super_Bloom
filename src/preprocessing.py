import numpy as np
import pandas as pd

BULB_SIZE_MAP = {"10/11": 10.5, "11/12": 11.5, "12/+": 13.0}
SENSOR_COLS = ["temp_avg", "humidity_avg", "light_hours", "soil_moisture"]


def clean_and_engineer_features(
    df: pd.DataFrame, iqr_bounds: dict | None = None
) -> tuple[pd.DataFrame, dict]:
    """
    Preprocess raw tulip cultivation data without leaking future statistics.
    If iqr_bounds is None, bounds are computed from df (use on training set only).
    """
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["farm_id", "date"]).reset_index(drop=True)

    # 1. Time-weighted interpolation for missing sensor readings per farm
    interpolated_groups = []
    for _, group in data.groupby("farm_id", sort=False):
        g = group.set_index("date")
        g[SENSOR_COLS] = g[SENSOR_COLS].interpolate(method="time").ffill().bfill()
        interpolated_groups.append(g.reset_index())
    data = pd.concat(interpolated_groups, ignore_index=True)

    # 2. IQR outlier filtering for extreme weather events
    if iqr_bounds is None:
        iqr_bounds = {}
        for col in SENSOR_COLS:
            q1 = data[col].quantile(0.25)
            q3 = data[col].quantile(0.75)
            iqr = q3 - q1
            iqr_bounds[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    for col, (low, high) in iqr_bounds.items():
        data[col] = data[col].clip(lower=low, upper=high)

    # 3. Agronomic Feature Engineering
    # Growing Degree Days (base temp = 5°C for tulips)
    data["gdd_daily"] = np.maximum(0.0, data["temp_avg"] - 5.0)
    data["gdd_cumulative_7d"] = data.groupby("farm_id")["gdd_daily"].transform(
        lambda s: s.rolling(window=7, min_periods=1).sum()
    )

    # Bulb Energy Index: scales bulb size caliber with chilling status, light, and forcing progress
    data["bulb_size_num"] = data["bulb_size"].map(BULB_SIZE_MAP).fillna(11.5)
    chill_factor = data["chilling_complete"].astype(float).replace(
        {0.0: 0.6, 1.0: 1.0}
    )
    data["bulb_energy_index"] = (
        (data["bulb_size_num"] ** 2)
        * chill_factor
        * (data["light_hours"] / 12.0)
        * np.log1p(data["forcing_day"])
    )

    # Cyclical seasonality features
    doy = data["date"].dt.dayofyear
    data["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    data["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)
    data["chilling_complete_int"] = data["chilling_complete"].astype(int)

    # Sort strictly chronologically for time-series splitting
    data = data.sort_values("date").reset_index(drop=True)
    return data, iqr_bounds
