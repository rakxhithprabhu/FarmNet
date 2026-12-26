# 🌾 Smart Agriculture Platform

An **Integrated Machine Learning-Based Smart Agriculture Platform** that provides:

| Module | Purpose | Technique |
|---|---|---|
| **Yield Prediction** | Forecast crop yield (tons/hectare) | RF, XGBoost, Linear Regression |
| **Disease Detection** | Classify crop leaf diseases (37 classes) | CNN (EfficientNetB0 transfer learning) |
| **Recommendation** | Rank crops and suggest fertiliser / medicine | Random Forest and rule-based engine |

> **No IoT / embedded hardware required.** Weather data is fetched via API.

---

## Project Structure

```
FarmNet/
├── config/
│   └── settings.py              # Central configuration
├── data/
│   ├── crop_yield.csv            # Yield training data
│   └── crop_recommendation.csv   # Crop recommendation training data
├── models/                       # Persisted model artefacts
├── modules/
│   ├── yield_prediction/
│   │   ├── preprocessing.py      # Data cleaning & feature encoding
│   │   └── predict.py            # Inference helper
│   ├── disease_detection/
│   │   ├── disease_info.py       # Disease descriptions & actions
│   │   ├── preprocessing.py      # Image preprocessing & augmentation
│   │   └── predict.py            # Image classification inference
│   └── recommendation/
│       ├── crop_predictor.py     # Streamlit crop ranking compatibility helper
│       ├── data_loader.py        # Local recommendation CSV loading
│       ├── predict.py            # Saved-artifact inference helper
│       ├── preprocessing.py      # Feature preparation
│       ├── explainability.py     # SHAP explainability reports
│       ├── model.py              # Model factory
│       ├── utils.py              # Evaluation & robustness helpers
│       ├── rules_kb.json         # Structured treatment and fertilizer rules
│       └── engine.py             # Fertiliser / medicine rules
├── training/
│   ├── train_disease.py          # Disease model training
│   ├── train_yield.py            # Yield model comparison & selection
│   └── train_recommendation.py   # Recommendation training, tuning & reports
├── api/
│   ├── main.py                   # FastAPI app entry-point
│   ├── services/
│   │   └── weather.py            # OpenWeather integration
│   └── routers/
│       ├── yield_router.py       # /api/yield endpoints
│       ├── disease_router.py     # /api/disease endpoints
│       └── recommendation_router.py  # /api/recommend endpoints
├── ui/
│   ├── app.py                    # Streamlit dashboard
│   ├── api_client.py             # Backend API client
│   ├── components.py             # Reusable UI result components
│   └── styles.py                 # Theme CSS & icons
├── tests/
│   ├── mock_data.py
│   ├── test_yield_prediction.py
│   ├── test_disease_detection.py
│   ├── test_recommendation.py
│   ├── test_input_sources.py
│   ├── test_weather.py
│   ├── test_ui.py
│   └── test_api.py
├── .python-version               # Target Python version (3.12.11)
└── requirements.txt
```

---

## Quick Start (Windows)

This starts the FastAPI backend and Streamlit UI using the saved models. Run the
commands from the repository root (the folder containing `requirements.txt`) in
PowerShell. The project targets Python 3.12.11 (see `.python-version`).

### 1. Create the environment and install dependencies

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Confirm `python --version` reports Python 3.12.x.

If PowerShell blocks activation, allow it for this terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Check the saved model files

The prediction endpoints need these files under `models\`:

- `yield_model.joblib`
- `crop_recommendation.joblib`
- `disease_model.keras` and `disease_classes.json`

Training is not needed when these files are already present. Model files are
ignored by Git, so a fresh checkout may need them restored or trained before
predictions will work.

The Crop Recommendation page also uses `data\crop_recommendation.csv` for its
soil, season, and water-source choices and model training.

### 3. Configure weather lookup (optional)

Only location-based yield and crop recommendation requests need an OpenWeather
API key. Create a local `.env` file in the repository root with:

```text
WEATHER_API_KEY=your-openweather-api-key
```

The backend loads this file automatically. Do not commit the key or put it in
the Streamlit UI.

### 4. Start the backend

In the first PowerShell terminal, from the repository root with `.venv` active:

```powershell

python -m uvicorn api.main:app --reload --port 8000

```

Leave this terminal running. Open **http://127.0.0.1:8000/** to check the health
response, or **http://127.0.0.1:8000/docs** to try the API.

### 5. Start the UI

Open a second PowerShell terminal with its working directory set to the
repository root, then activate the same environment:

```powershell

streamlit run ui/app.py

```

Open **http://localhost:8501**. The UI connects to the backend at
`http://127.0.0.1:8000` by default; keep both terminals running.

In the sidebar, select **Disease Detection**, **Crop Recommendation**, or **Crop
Yield Prediction**. Provide the requested inputs, including a leaf image for
disease detection. For location-based yield or crop recommendations, configure
the weather API key in step 3.

### Optional: train or retrain models

Training is separate from starting the app and requires the appropriate training
data. The disease model requires the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset):

```powershell
python -m training.train_disease data/color
```

Yield and crop recommendation training use `data\crop_yield.csv` and
`data\crop_recommendation.csv`, respectively. Train the crop model before using
the Crop Recommendation page if `models\crop_recommendation.joblib` is absent:

```powershell
python -m training.train_yield
python -m training.train_recommendation
```

### Run tests

```powershell
python -m pytest -q
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/api/yield/predict` | Predict crop yield |
| `POST` | `/api/yield/train` | Train / retrain yield model |
| `POST` | `/api/disease/predict` | Classify leaf disease (image upload) |
| `POST` | `/api/disease/train` | Train disease model |
| `POST` | `/api/recommend/` | Get fertiliser & medicine recommendation |
| `POST` | `/api/recommend/crop` | Rank crops from soil and weather inputs |

---

## Model Design Decisions

### Yield Prediction
- **Random Forest** – robust to outliers, handles non-linear relationships, and provides feature importance.
- **XGBoost** – gradient boosting often achieves the lowest error on tabular data.
- **Linear Regression** – serves as a simple baseline for comparison.
- The best model is selected automatically based on test RMSE.

### Disease Detection
- **EfficientNetB0 with transfer learning** – pre-trained on ImageNet and fine-tuned across 37 PlantVillage crop/disease classes (saved with `models/disease_classes.json` and `models/disease_metadata.json`).
- Data augmentation and class-balanced training help prevent over-fitting.
- Includes rich disease descriptions, health status, suggested actions, and top predictions.

### Recommendation Engine
- A trained **Random Forest** ranks crops from soil, nutrients, and weather data.
- A **transparent, rule-based** system maps disease classes to medicines and yield levels to fertiliser suggestions.
- Weather adjustments (temperature, humidity) modify recommendations in real time.
- Easy for domain experts to audit and extend without retraining.

---

## Deployment Recommendations

1. **Containerise** with Docker (one container per service or a single multi-stage image).
2. Serve the FastAPI app behind **Gunicorn + Uvicorn workers** for production.
3. Store trained models in **cloud object storage** (S3 / GCS) and load at startup.
4. Add **authentication** (OAuth2 / API keys) before exposing endpoints publicly.
5. Use **CI/CD** (GitHub Actions) to run tests and rebuild Docker images on push.
