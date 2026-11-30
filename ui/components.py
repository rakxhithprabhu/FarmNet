"""Reusable Streamlit presentation helpers."""

from __future__ import annotations

from typing import Any

import streamlit as st

from modules.disease_detection.disease_info import get_disease_details


def show_recommendations(result: dict[str, Any]) -> None:
    recommendations = result.get("recommendations")
    if not isinstance(recommendations, list) or not recommendations:
        st.error("The recommendation service returned no crop recommendations.")
        return
    st.subheader("Recommended Crops")
    for index, item in enumerate(recommendations[:3], start=1):
        crop = item.get("crop")
        confidence = item.get("confidence")
        if not isinstance(crop, str) or not isinstance(confidence, (int, float)):
            st.error("The recommendation service returned an invalid result.")
            return
        st.metric(f"{index}. {crop.title()}", f"{confidence:.1%}")


def show_yield_result(result: dict[str, Any]) -> None:
    prediction = result.get("predicted_yield")
    unit = result.get("unit", "tons/hectare")
    if not isinstance(prediction, (int, float)):
        st.error("The yield service returned an invalid result.")
        return
    st.subheader("Predicted Yield")
    st.metric("Estimated production", f"{prediction:.2f} {unit}")
    weather = result.get("weather")
    if isinstance(weather, dict):
        st.caption(
            "Automatically retrieved: "
            f"{weather.get('temperature', 0):.1f} °C, "
            f"{weather.get('humidity', 0):.0f}% humidity, "
            f"{weather.get('rainfall', 0):.1f} mm rainfall"
        )


def show_disease_result(result: dict[str, Any]) -> None:
    disease = result.get("disease_class")
    confidence = result.get("confidence")
    if not isinstance(disease, str) or not isinstance(confidence, (int, float)):
        st.error("The disease service returned an invalid result.")
        return

    fallback = get_disease_details(disease)
    crop = result.get("crop") if isinstance(result.get("crop"), str) else fallback.crop
    disease_name = (
        result.get("disease_name")
        if isinstance(result.get("disease_name"), str)
        else fallback.disease_name
    )
    is_healthy = (
        result.get("is_healthy")
        if isinstance(result.get("is_healthy"), bool)
        else fallback.is_healthy
    )
    status = result.get("status") if isinstance(result.get("status"), str) else fallback.status
    description = (
        result.get("description")
        if isinstance(result.get("description"), str)
        else fallback.description
    )
    suggested_action = (
        result.get("suggested_action")
        if isinstance(result.get("suggested_action"), str)
        else fallback.suggested_action
    )

    st.subheader("Disease Detection Result")
    if is_healthy:
        st.success(f"Status: {status} — No disease detected on {crop}")
    else:
        st.warning(f"Status: {status} — {crop} requires attention")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Detected Disease", f"{crop} - {disease_name}")
    with col2:
        st.metric("Confidence", f"{confidence:.1%}")
    st.progress(min(max(float(confidence), 0.0), 1.0))

    with st.container(border=True):
        st.markdown("**Disease Information**")
        st.write(description)
        st.markdown("**Suggested Management Action**")
        st.info(suggested_action)

    top_predictions = result.get("top_predictions")
    if isinstance(top_predictions, list) and len(top_predictions) > 1:
        with st.expander("Top candidate predictions"):
            for idx, item in enumerate(top_predictions[:3], start=1):
                if not isinstance(item, dict):
                    continue
                item_crop = item.get("crop", "")
                item_name = item.get("disease_name", item.get("disease_class", ""))
                item_conf = item.get("confidence", 0.0)
                if isinstance(item_conf, (int, float)):
                    st.write(f"{idx}. **{item_crop} - {item_name}** ({item_conf:.1%})")
