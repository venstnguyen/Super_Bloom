import base64
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from src.preprocessing import clean_and_engineer_features

st.set_page_config(page_title="Super Bloom | Tulip Yield Engine", layout="wide")


@st.cache_data
def image_data_uri(filename: str) -> str:
    image_path = Path(__file__).parent / "Resources" / filename
    image = Image.open(image_path).convert("RGBA")
    pixels = []
    for red, green, blue, alpha in image.getdata():
        if max(red, green, blue) - min(red, green, blue) <= 18 and min(
            red, green, blue
        ) >= 150:
            alpha = 0
        pixels.append((red, green, blue, alpha))
    image.putdata(pixels)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


sun_image = image_data_uri("8bit_sun.jpg")
pink_flower_image = image_data_uri("pink_tulip.jpg")
red_flower_image = image_data_uri("red_tulip.png")

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f8f9fc;
        color: #202633;
        font-family: "Avenir Next", "Trebuchet MS", "Segoe UI", sans-serif;
        font-weight: 600;
    }
    [data-testid="stHeader"] {
        background: rgba(248, 249, 252, 0.9);
    }
    [data-testid="stSidebar"] {
        display: none;
    }
    .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stForm"] {
        background: #ffffff;
        border: 1px solid #e8eaf0;
        border-radius: 10px;
        padding: 1rem 1rem 0.25rem;
        box-shadow: 0 1px 3px rgba(20, 25, 40, 0.05);
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e8eaf0;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        min-height: 88px;
    }
    [data-testid="stMetricLabel"] {
        color: #687184;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #ed329a;
        font-weight: 700;
    }
    h1, h2, h3, label {
        font-weight: 700;
    }
    button[kind="primary"] {
        background: #ed329a;
        border-color: #ed329a;
        color: #ffffff;
    }
    button[kind="primary"]:hover {
        background: #d91f86;
        border-color: #d91f86;
        color: #ffffff;
    }
    .harvest-label {
        color: #687184;
        font-size: 0.875rem;
    }
    .harvest-value {
        color: #20a36a;
        font-size: 1.75rem;
        font-weight: 650;
        line-height: 1.25;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"""
    <style>
    .brand-header {{
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
        min-height: 82px;
        margin: 0 0 1.2rem;
        text-align: center;
    }}
    .brand-header img {{
        position: fixed;
        z-index: 20;
        top: 3.75rem;
        left: 1.25rem;
        width: 64px;
        height: 64px;
        object-fit: contain;
        image-rendering: pixelated;
        mix-blend-mode: multiply;
    }}
    .brand-header h1 {{
        margin: 0;
        font-size: 2.25rem;
        font-weight: 750;
        line-height: 1.15;
        text-align: center;
    }}
    [data-testid="stForm"] {{
        position: relative;
        overflow: visible;
    }}
    [data-testid="stForm"]::after {{
        content: "";
        position: absolute;
        z-index: 3;
        pointer-events: none;
        top: -46px;
        right: 24px;
        width: 38px;
        height: 54px;
        background: url("{red_flower_image}") center / contain no-repeat;
        image-rendering: pixelated;
        mix-blend-mode: multiply;
    }}
    [data-testid="stMetric"] {{
        position: relative;
        overflow: visible;
    }}
    [data-testid="stMetric"]::after {{
        content: "";
        position: absolute;
        z-index: 3;
        pointer-events: none;
        top: -39px;
        right: 10px;
        width: 28px;
        height: 40px;
        background: url("{pink_flower_image}") center / contain no-repeat;
        image-rendering: pixelated;
        mix-blend-mode: multiply;
    }}
    .forecast-heading {{
        margin: 1.5rem 0 1rem;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.25;
    }}
    .forecast-word {{
        position: relative;
        display: inline-block;
    }}
    .forecast-flower {{
        position: absolute;
        left: 0;
        bottom: calc(100% - 8px);
        width: 22px;
        height: 30px;
        object-fit: contain;
        image-rendering: pixelated;
        mix-blend-mode: multiply;
        pointer-events: none;
    }}
    .page-footer-flowers {{
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        min-height: 76px;
        margin-top: 1.25rem;
        padding: 0 1.5rem;
    }}
    .page-footer-flowers img {{
        width: 36px;
        height: 58px;
        object-fit: contain;
        image-rendering: pixelated;
        mix-blend-mode: multiply;
    }}
    .page-footer-flowers .right-flowers {{
        display: flex;
        align-items: flex-end;
        gap: 0.5rem;
    }}
    </style>
    <div class="brand-header">
        <img src="{sun_image}" alt="" />
        <h1>Super Bloom: Agricultural Yield Prediction Engine</h1>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    bundle = joblib.load("models/best_model.joblib")
    with open("models/metrics.json") as f:
        metrics = json.load(f)
    df = pd.read_csv("data/raw_tulip_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    return (
        bundle["model"],
        bundle["iqr_bounds"],
        bundle.get("interval_radius"),
        metrics,
        df,
    )


model, iqr_bounds, interval_radius, metrics, raw_df = load_artifacts()

# --- Prediction Controls ---
farm_map = (
    raw_df[["farm_id", "farm_name"]]
    .drop_duplicates()
    .set_index("farm_name")["farm_id"]
    .to_dict()
)
farm_names = list(farm_map)
default_farm = "Dutch Valley Tulips"
farm_index = farm_names.index(default_farm) if default_farm in farm_names else 0
varieties = sorted(raw_df["variety"].unique())
default_variety = "Dutch Master"
variety_index = (
    varieties.index(default_variety) if default_variety in varieties else 0
)
with st.form("prediction_controls"):
    st.subheader("Prediction Controls")
    farm_col, variety_col = st.columns(2)
    with farm_col:
        selected_farm_name = st.selectbox(
            "Farm Location", farm_names, index=farm_index
        )
    with variety_col:
        selected_variety = st.selectbox(
            "Tulip Variety", varieties, index=variety_index
        )
    horizon = st.slider(
        "Prediction Horizon (Days)", min_value=7, max_value=90, value=30
    )
    range_labels = st.columns(3)
    range_labels[0].caption("7 days")
    range_labels[1].caption(f"{horizon} days")
    range_labels[2].caption("90 days")
    st.form_submit_button(
        "Generate Prediction", type="primary", use_container_width=True
    )
selected_farm_id = farm_map[selected_farm_name]

# --- Build Forecast Window ---
latest_date = raw_df["date"].max()
future_dates = pd.date_range(
    start=latest_date + pd.Timedelta(days=1), periods=horizon, freq="D"
)

rng = np.random.default_rng(7)
forecast_raw = pd.DataFrame(
    {
        "farm_id": selected_farm_id,
        "date": future_dates,
        "variety": selected_variety,
        "bulb_size": "12/+",
        "temp_avg": 17.5
        + 3.0 * np.sin(np.linspace(0, 2, horizon))
        + rng.normal(0, 1.5, horizon),
        "humidity_avg": np.clip(70.0 + rng.normal(0, 4.0, horizon), 45, 90),
        "light_hours": np.clip(12.5 + np.linspace(0, 1.5, horizon), 8, 16),
        "soil_moisture": np.clip(46.0 + rng.normal(0, 3.0, horizon), 30, 65),
        "forcing_day": np.clip(np.arange(10, 10 + horizon), 1, 28),
        "chilling_complete": True,
    }
)

# Inject a simulated cold snap for weather alert demonstration
if horizon >= 10:
    forecast_raw.loc[7, "temp_avg"] = 4.2

forecast_df, _ = clean_and_engineer_features(forecast_raw, iqr_bounds=iqr_bounds)
preds = model.predict(forecast_df)
forecast_df["predicted_yield"] = preds
if interval_radius is not None:
    forecast_df["ci_low"] = np.maximum(0, preds - interval_radius)
    forecast_df["ci_high"] = preds + interval_radius

# --- Prediction Summary ---
avg_daily = forecast_df["predicted_yield"].mean()
total_yield = forecast_df["predicted_yield"].sum()
peak_idx = forecast_df["predicted_yield"].idxmax()
peak_date = forecast_df.loc[peak_idx, "date"]
opt_week = (
    f"{(peak_date - pd.Timedelta(days=3)).strftime('%b %d')} - "
    f"{(peak_date + pd.Timedelta(days=3)).strftime('%b %d')}"
)

st.subheader("Prediction Summary")
avg_col, total_col = st.columns(2)
avg_col.metric(f"Average Daily Yield ({horizon} days)", f"{avg_daily:.0f} stems")
total_col.metric(f"Total Yield ({horizon} days)", f"{total_yield:,.0f} stems")

harvest_col, alert_col = st.columns(2)
with harvest_col.container(border=True):
    st.markdown(
        f'<div class="harvest-label">Optimal Harvest Week</div>'
        f'<div class="harvest-value">{opt_week}</div>',
        unsafe_allow_html=True,
    )
with alert_col.container(border=True):
    st.markdown("#### ⚠️ Upcoming Alerts")
    cold_days = forecast_raw[forecast_raw["temp_avg"] < 8.0]
    if not cold_days.empty:
        for _, row in cold_days.iterrows():
            st.warning(
                f"Weather Alert ({row['date'].strftime('%b %d')}): Low temperature "
                f"({row['temp_avg']:.1f}°C) may slow stem elongation."
            )
    else:
        st.success("No yield-impacting weather anomalies detected in this window.")

# --- Quality Distribution ---
st.subheader("Expected Quality Distribution")
quality_fig = go.Figure(
    go.Bar(
        x=[58, 31, 11],
        y=["Premium (40+ cm)", "Standard (30–40 cm)", "Short (<30 cm)"],
        orientation="h",
        marker_color="#ed329a",
        text=["58%", "31%", "11%"],
        textposition="outside",
        cliponaxis=False,
    )
)
quality_fig.update_layout(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(title=None, range=[0, 68], showgrid=False, ticksuffix="%"),
    yaxis=dict(title=None, autorange="reversed"),
    height=230,
    margin=dict(l=10, r=40, t=10, b=15),
    showlegend=False,
)
st.plotly_chart(quality_fig, use_container_width=True)

# --- Forecast Chart ---
fig = go.Figure()
if interval_radius is not None:
    fig.add_trace(
        go.Scatter(
            x=pd.concat([forecast_df["date"], forecast_df["date"][::-1]]),
            y=pd.concat([forecast_df["ci_high"], forecast_df["ci_low"][::-1]]),
            fill="toself",
            fillcolor="rgba(237, 50, 154, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Approx. 90% Prediction Interval",
        )
    )
fig.add_trace(
    go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["predicted_yield"],
        mode="lines+markers",
        name="Predicted Yield",
        line=dict(color="#ed329a", width=2.5),
    )
)
fig.update_layout(
    title=f"Yield Forecast: {selected_variety} @ {selected_farm_name}",
    yaxis_title="Stems / m²",
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=55, b=20),
)
if interval_radius is None:
    st.info("Prediction interval unavailable. Retrain the model to generate one.")
st.markdown(
    f"""
    <h3 class="forecast-heading">
        Yield <span class="forecast-word">
            <img class="forecast-flower" src="{pink_flower_image}" alt="" />
            Forecast
        </span>
    </h3>
    """,
    unsafe_allow_html=True,
)
st.plotly_chart(fig, use_container_width=True)

# --- Model Benchmark Table ---
with st.expander("Model Benchmark (Chronological Test Set)"):
    bench_rows = [{"Model": k, **v["test"]} for k, v in metrics.items()]
    st.dataframe(
        pd.DataFrame(bench_rows), use_container_width=True, hide_index=True
    )

st.markdown(
    f"""
    <div class="page-footer-flowers" aria-hidden="true">
        <img src="{red_flower_image}" alt="" />
        <div class="right-flowers">
            <img src="{pink_flower_image}" alt="" />
            <img src="{red_flower_image}" alt="" />
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
