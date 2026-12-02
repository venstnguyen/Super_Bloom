import os

import numpy as np
import pandas as pd

FARMS = [
    ("T101", "Skagit Valley Blooms"),
    ("T102", "Holland Ridge Farms"),
    ("T103", "Dutch Valley Tulips"),
    ("T104", "Windmill Flora Co."),
    ("T105", "Cascade Bulb Growers"),
    ("T106", "Woodburn Tulip Acres"),
    ("T107", "Keukenhof West"),
    ("T108", "Pacific Stem Farms"),
]

VARIETIES = {
    "Dutch Master": 1.05,
    "Apricot Beauty": 0.95,
    "Queen of Night": 0.90,
    "Triumph Mix": 1.00,
    "Apeldoorn": 1.08,
    "Strong Gold": 1.12,
    "Pink Impression": 1.04,
    "Barcelona": 0.96,
    "Negrita": 0.92,
    "Purple Flag": 0.98,
    "White Dream": 1.01,
    "Red Impression": 1.06,
}

BULB_SIZES = {"10/11": 0.85, "11/12": 1.0, "12/+": 1.18}


def generate_dataset(
    seed: int = 42, output_path: str = "data/raw_tulip_data.csv"
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2022-01-01", end="2024-12-31", freq="D")
    rows = []

    for farm_id, farm_name in FARMS:
        farm_effect = rng.uniform(0.92, 1.08)
        for date in dates:
            day_of_year = date.timetuple().tm_yday
            # Seasonal temperature & light cycles
            temp_avg = (
                14.0
                + 7.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
                + rng.normal(0, 2.2)
            )
            humidity_avg = np.clip(
                70.0 - 0.5 * (temp_avg - 14.0) + rng.normal(0, 6.0), 35, 98
            )
            light_hours = np.clip(
                12.0
                + 3.5 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
                + rng.normal(0, 0.8),
                6,
                17,
            )
            soil_moisture = np.clip(45.0 + rng.normal(0, 7.0), 20, 75)

            variety = rng.choice(list(VARIETIES.keys()))
            bulb_size = rng.choice(list(BULB_SIZES.keys()), p=[0.25, 0.45, 0.30])
            forcing_day = int(rng.integers(1, 29))
            chilling_complete = bool(rng.random() > 0.08)

            # Non-linear agronomic yield relationship (stems / m^2)
            temp_opt = np.exp(-0.5 * ((temp_avg - 17.5) / 5.5) ** 2)
            moisture_opt = np.exp(-0.5 * ((soil_moisture - 46.0) / 14.0) ** 2)
            forcing_curve = 1.0 - np.exp(-forcing_day / 9.0)
            chill_mult = 1.0 if chilling_complete else 0.62

            base_yield = (
                260.0
                * farm_effect
                * VARIETIES[variety]
                * BULB_SIZES[bulb_size]
                * temp_opt
                * moisture_opt
                * (0.65 + 0.35 * forcing_curve)
                * (0.8 + 0.025 * light_hours)
                * chill_mult
            )
            noise = rng.normal(0, 22.0)
            yield_stems = max(25.0, base_yield + noise)

            rows.append(
                {
                    "farm_id": farm_id,
                    "farm_name": farm_name,
                    "date": date,
                    "variety": variety,
                    "bulb_size": bulb_size,
                    "temp_avg": round(temp_avg, 2),
                    "humidity_avg": round(humidity_avg, 2),
                    "light_hours": round(light_hours, 2),
                    "soil_moisture": round(soil_moisture, 2),
                    "forcing_day": forcing_day,
                    "chilling_complete": chilling_complete,
                    "yield": round(yield_stems, 1),
                }
            )

    df = pd.DataFrame(rows)

    # Inject ~4% missing sensor readings
    for col in ["temp_avg", "humidity_avg", "light_hours", "soil_moisture"]:
        mask = rng.random(len(df)) < 0.04
        df.loc[mask, col] = np.nan

    # Inject ~1.5% extreme weather outliers
    outlier_idx = rng.choice(df.index, size=int(0.015 * len(df)), replace=False)
    df.loc[outlier_idx, "temp_avg"] += rng.choice(
        [-25.0, 25.0], size=len(outlier_idx)
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df):,} rows -> {output_path}")
    return df


if __name__ == "__main__":
    generate_dataset()
