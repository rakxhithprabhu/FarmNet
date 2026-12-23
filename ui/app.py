"""FarmTech Streamlit dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from config.settings import RECOMMENDATION_DATASET_PATH

try:
    from ui.api_client import (
        FarmNetAPIError,
        predict_disease,
        predict_yield,
        recommend_crop,
        resolve_api_url,
    )
    from ui.components import (
        render_page_header,
        render_section_heading,
        render_sidebar,
        render_weather_card,
        show_disease_result,
        show_recommendations,
        show_yield_result,
    )
    from ui.local_service import (
        configure_weather_api_key,
        predict_disease_local,
        predict_yield_local,
        recommend_crop_local,
    )
    from ui.styles import HEADER_ICONS, inject_theme_css
except ModuleNotFoundError:
    from api_client import (
        FarmNetAPIError,
        predict_disease,
        predict_yield,
        recommend_crop,
        resolve_api_url,
    )
    from components import (
        render_page_header,
        render_section_heading,
        render_sidebar,
        render_weather_card,
        show_disease_result,
        show_recommendations,
        show_yield_result,
    )
    from local_service import (
        configure_weather_api_key,
        predict_disease_local,
        predict_yield_local,
        recommend_crop_local,
    )
    from styles import HEADER_ICONS, inject_theme_css

st.set_page_config(
    page_title="FarmTech",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = resolve_api_url(st.secrets)
configure_weather_api_key(st.secrets)

NAV_ITEMS = [
    ("Crop Yield Prediction", "Yield Prediction", "📈"),
    ("Crop Recommendation", "Crop Recommendation", "🌿"),
    ("Disease Detection", "Disease Detection", "🛡️"),
    ("Home", "Overview", "🏠"),
]


def _home() -> None:
    render_page_header(
        "FarmTech",
        "Smart Agriculture Platform — AI-powered decision support for modern farming",
        "home",
    )
    left, middle, right = st.columns(3, gap="medium")
    with left:
        st.markdown(
            f"""
            <div class="ft-home-card">
                <img src="{HEADER_ICONS['yield']}" width="38" height="38" alt="" />
                <h3>Crop Yield Prediction</h3>
                <p>Use environmental, soil, and crop inputs with live weather data to estimate yield in tons/hectare.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Yield Prediction", type="primary", use_container_width=True):
            st.session_state.page = "Crop Yield Prediction"
            st.rerun()
    with middle:
        st.markdown(
            f"""
            <div class="ft-home-card">
                <img src="{HEADER_ICONS['crop']}" width="38" height="38" alt="" />
                <h3>Crop Recommendation</h3>
                <p>Rank suitable crops from soil nutrients (N, P, K), pH, season, and local weather conditions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Crop Recommendation", type="primary", use_container_width=True):
            st.session_state.page = "Crop Recommendation"
            st.rerun()
    with right:
        st.markdown(
            f"""
            <div class="ft-home-card">
                <img src="{HEADER_ICONS['disease']}" width="38" height="38" alt="" />
                <h3>Disease Detection</h3>
                <p>Upload a crop leaf image to detect diseases, inspect confidence scores, and view treatment advice.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Disease Detection", type="primary", use_container_width=True):
            st.session_state.page = "Disease Detection"
            st.rerun()


def _yield_page() -> None:
    render_page_header(
        "Crop Yield Prediction",
        "Estimate your crop yield using soil and weather parameters",
        "yield",
    )

    last_result = st.session_state.get("last_yield_result")
    last_weather = last_result.get("weather") if isinstance(last_result, dict) else None
    last_location = st.session_state.get("last_yield_location", "")

    with st.form("yield_form"):
        render_section_heading("Farmer Inputs", "farmer")
        col1, col2, col3, col4 = st.columns(4)
        area = col1.number_input("Area (hectares)", min_value=0.01, value=2.5)
        soil = col2.selectbox("Soil type", ["clay", "loamy", "sandy", "black", "red"])
        crop = col3.selectbox("Crop type", ["rice", "wheat", "maize", "cotton", "sugarcane"])
        season = col4.selectbox("Season", ["kharif", "rabi", "summer", "winter"])

        w_col1, w_col2, w_col3, _ = st.columns(4)
        temperature_c = w_col1.number_input(
            "Temperature (°C)",
            min_value=-50.0,
            max_value=70.0,
            value=None,
            placeholder="Auto from location",
        )
        humidity_pct = w_col2.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=None,
            placeholder="Auto from location",
        )
        rainfall_mm = w_col3.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=None,
            placeholder="Auto from location",
        )

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        render_section_heading("API Inputs (Weather & Location)", "weather")
        loc_col, weather_col = st.columns([3.2, 1.3], gap="medium")
        with loc_col:
            location = st.text_input("Location", placeholder="Bengaluru, Karnataka")
        with weather_col:
            render_weather_card(last_weather, last_location)

        st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("📊  Predict Yield", type="primary")

    if submitted:
        if area <= 0:
            st.error("Area must be greater than zero.")
            return
        missing_weather = any(v is None for v in (temperature_c, humidity_pct, rainfall_mm))
        if missing_weather and not location.strip():
            st.error("Enter a farm location so weather data can be retrieved.")
            return

        payload: dict[str, object] = {
            "soil_type": soil,
            "area_hectares": area,
            "crop_type": crop,
            "season": season,
        }
        if location.strip():
            payload["location"] = location.strip()
        if temperature_c is not None:
            payload["temperature_c"] = temperature_c
        if humidity_pct is not None:
            payload["humidity_pct"] = humidity_pct
        if rainfall_mm is not None:
            payload["rainfall_mm"] = rainfall_mm

        try:
            with st.spinner("Getting automatic data and predicting yield..."):
                result = (
                    predict_yield(payload, API_URL)
                    if API_URL
                    else predict_yield_local(payload)
                )
            st.session_state["last_yield_result"] = result
            st.session_state["last_yield_location"] = location.strip()
            st.rerun()
        except FarmNetAPIError as exc:
            st.error(str(exc))
            return

    if isinstance(last_result, dict):
        show_yield_result(last_result)


def _recommendation_page() -> None:
    render_page_header(
        "Crop Recommendation",
        "Rank suitable crops from soil nutrients, climate, and field conditions",
        "crop",
    )
    if not RECOMMENDATION_DATASET_PATH.is_file():
        st.error(
            "Crop Recommendation requires the dataset file "
            f"`{RECOMMENDATION_DATASET_PATH}` to populate its input choices. "
            "Restore that file from the project dataset before using this page."
        )
        return

    recommendation_data = pd.read_csv(
        RECOMMENDATION_DATASET_PATH,
        usecols=["SOIL", "SEASON", "WATER_SOURCE"],
    )
    soil_options = (
        recommendation_data["SOIL"].dropna().astype(str).str.strip().drop_duplicates().tolist()
    )
    season_options = (
        recommendation_data["SEASON"].dropna().astype(str).str.strip().drop_duplicates().tolist()
    )
    water_source_options = (
        recommendation_data["WATER_SOURCE"].dropna().astype(str).str.strip().drop_duplicates().tolist()
    )

    last_result = st.session_state.get("last_rec_result")
    last_weather = last_result.get("weather") if isinstance(last_result, dict) else None
    last_location = st.session_state.get("last_rec_location", "")

    with st.form("recommendation_form"):
        render_section_heading("Farmer Inputs", "farmer")
        s_col, w_col, sea_col = st.columns(3)
        soil = s_col.selectbox("Soil type", soil_options)
        water_source = w_col.selectbox("Water source", water_source_options)
        season = sea_col.selectbox("Season", season_options)

        n_col, p_col, k_col, ph_col = st.columns(4)
        nitrogen = n_col.number_input("Nitrogen (N)", min_value=0.0, value=90.0)
        phosphorus = p_col.number_input("Phosphorus (P)", min_value=0.0, value=42.0)
        potassium = k_col.number_input("Potassium (K)", min_value=0.0, value=43.0)
        soil_ph = ph_col.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)

        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        render_section_heading("API Inputs (Weather & Location)", "weather")
        loc_col, weather_col = st.columns([3.2, 1.3], gap="medium")
        with loc_col:
            location = st.text_input("Location", placeholder="Bengaluru, Karnataka")
        with weather_col:
            render_weather_card(last_weather, last_location)

        st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🌿  Recommend Crops", type="primary")

    if submitted:
        if not location.strip():
            st.error("Enter a farm location so weather data can be retrieved.")
            return
        payload = {
            "soil": soil,
            "season": season,
            "water_source": water_source,
            "soil_ph": soil_ph,
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "location": location.strip(),
            "top_k": 3,
        }
        try:
            with st.spinner("Getting automatic data and generating recommendations..."):
                result = (
                    recommend_crop(payload, API_URL)
                    if API_URL
                    else recommend_crop_local(payload)
                )
            st.session_state["last_rec_result"] = result
            st.session_state["last_rec_location"] = location.strip()
            st.rerun()
        except FarmNetAPIError as exc:
            st.error(str(exc))
            return

    if isinstance(last_result, dict):
        show_recommendations(last_result)


def _disease_page() -> None:
    render_page_header(
        "Disease Detection",
        "Upload a crop leaf image for AI disease classification and treatment guidance",
        "disease",
    )
    with st.container(border=True):
        render_section_heading("Upload Leaf Image", "leaf")
        image = st.file_uploader(
            "Crop leaf image",
            type=["jpg", "jpeg", "png", "webp", "gif"],
            help="Supported formats: JPEG, PNG, WEBP, GIF.",
        )

    if image is None:
        st.info("Select a crop leaf image above to preview it and run disease prediction.")
        return

    preview_col, result_col = st.columns([1, 1.4], gap="large")
    with preview_col:
        with st.container(border=True):
            st.subheader("Leaf Image Preview")
            st.image(image, caption=image.name, use_container_width=True)
            predict_clicked = st.button("🛡️  Predict Disease", type="primary", use_container_width=True)

    with result_col:
        if predict_clicked:
            try:
                with st.spinner("Uploading image and running disease detection..."):
                    image_bytes = image.getvalue()
                    content_type = getattr(image, "type", None)
                    result = (
                        predict_disease(
                            image_bytes,
                            image.name,
                            API_URL,
                            content_type=content_type,
                        )
                        if API_URL
                        else predict_disease_local(
                            image_bytes,
                            image.name,
                            content_type=content_type,
                        )
                    )
                st.session_state["last_disease_image"] = image.name
                st.session_state["last_disease_result"] = result
            except FarmNetAPIError as exc:
                st.error(str(exc))
                return

        if (
            st.session_state.get("last_disease_image") == image.name
            and isinstance(st.session_state.get("last_disease_result"), dict)
        ):
            show_disease_result(st.session_state["last_disease_result"])
        else:
            st.info("Click **Predict Disease** to analyze the uploaded leaf image.")


def main() -> None:
    inject_theme_css()
    valid_pages = {key for key, _, _ in NAV_ITEMS}
    current_page = st.session_state.get("page", "Crop Yield Prediction")
    if current_page not in valid_pages:
        current_page = "Crop Yield Prediction"

    selected_page = render_sidebar(NAV_ITEMS, current_page)
    if selected_page != current_page:
        st.session_state.page = selected_page
        st.rerun()
    st.session_state.page = current_page

    if current_page == "Home":
        _home()
    elif current_page == "Crop Yield Prediction":
        _yield_page()
    elif current_page == "Crop Recommendation":
        _recommendation_page()
    else:
        _disease_page()


if __name__ == "__main__":
    main()
