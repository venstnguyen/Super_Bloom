# Super Bloom

Super Bloom is a demo agricultural yield prediction project built with Python, scikit-learn, pandas, and Streamlit. It generates synthetic tulip-farm data, engineers agronomic features, benchmarks regression models, and presents yield forecasts in an interactive dashboard.

> **Note:** The dataset and forecast weather are synthetic. Dashboard forecasts and weather alerts are for demonstration, not real farm decisions.

## Requirements

- Python 3.10 or newer
- pip

## Run locally

Clone the repository and move into its directory:

```bash
git clone https://github.com/venstnguyen/Super_Bloom.git
cd Super_Bloom
```

Create and activate a virtual environment, then install the dependencies.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the requirements and build the dataset and model artifacts:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.data_generator
python src/train.py
```

Start the dashboard from the repository root:

```bash
streamlit run app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>) to open in your browser.

The generator creates `data/raw_tulip_data.csv`. Training saves `models/best_model.joblib` and `models/metrics.json`. Generate the data and train the model before launching the dashboard if these artifacts are missing.

## Project layout

```text
.
├── Resources/                  # Dashboard pixel-art images
├── data/                       # Generated synthetic dataset
├── models/                     # Trained model and benchmark metrics
├── src/
│   ├── data_generator.py       # Synthetic 8-farm, 3-year dataset
│   ├── preprocessing.py        # Sensor cleanup and feature engineering
│   └── train.py                # Chronological split and model benchmarks
├── app.py                      # Streamlit dashboard
└── requirements.txt
```
