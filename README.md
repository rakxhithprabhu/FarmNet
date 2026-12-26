# FarmNet

Machine learning-based Smart Agriculture Platform built with FastAPI and Streamlit.

| Module | Purpose | Model / Approach |
|---|---|---|
| **Yield Prediction** | Forecast crop yield (tons/ha) | Random Forest, XGBoost, Linear Regression |
| **Disease Detection** | Classify leaf diseases (37 classes) | EfficientNetB0 (transfer learning) |
| **Recommendation** | Rank crops and suggest fertilizer / treatment | Random Forest + rule-based engine |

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

## Quick Start (Windows / PowerShell)

**1. Install dependencies**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**2. Ensure required artifacts exist in `models/`**
- `yield_model.joblib`
- `crop_recommendation.joblib`
- `disease_model.keras` and `disease_classes.json`

**3. Configure weather API (optional)**
Create a `.env` file in the repository root for location-based weather lookup:

```text
WEATHER_API_KEY=your-openweather-api-key
```

**4. Run backend and UI (two separate terminals)**

```powershell
# Terminal 1: FastAPI backend ([http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
python -m uvicorn api.main:app --reload --port 8000

# Terminal 2: Streamlit UI (http://localhost:8501)
streamlit run ui/app.py
```

---

## Training

Run offline training scripts only when regenerating model artifacts:

```powershell
python -m training.train_yield
python -m training.train_recommendation
python -m training.train_disease data/color  # Requires PlantVillage dataset
```

## Testing

```powershell
python -m pytest -q
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/api/yield/predict` | Predict crop yield |
| `POST` | `/api/yield/train` | Train / retrain yield model |
| `POST` | `/api/disease/predict` | Classify leaf disease from uploaded image |
| `POST` | `/api/disease/train` | Train disease model |
| `POST` | `/api/recommend/` | Get fertilizer and treatment recommendations |
| `POST` | `/api/recommend/crop` | Rank crops from soil and weather inputs |