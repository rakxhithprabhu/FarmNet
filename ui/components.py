"""Reusable Streamlit presentation helpers for the FarmTech UI."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from modules.disease_detection.disease_info import get_disease_details

try:
    from ui.styles import (
        BRAND_LOGO_URI,
        HEADER_ICONS,
        RESULT_CROP_ART_URI,
        RESULT_YIELD_ART_URI,
        SECTION_ICONS,
        SIDEBAR_FIELD_URI,
        WEATHER_SUN_ICON_URI,
    )
except ModuleNotFoundError:
    from styles import (
        BRAND_LOGO_URI,
        HEADER_ICONS,
        RESULT_CROP_ART_URI,
        RESULT_YIELD_ART_URI,
        SECTION_ICONS,
        SIDEBAR_FIELD_URI,
        WEATHER_SUN_ICON_URI,
    )


def _render_html(markup: str) -> None:
    """Render HTML via st.markdown without blank lines or indentation that trigger code blocks."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def render_sidebar(nav_items: list[tuple[str, str, str]], current_page: str) -> str:
    """Render the fixed FarmTech sidebar and return the selected page key."""
    with st.sidebar:
        _render_html(
            f"""
            <div class="ft-brand">
                <img src="{BRAND_LOGO_URI}" alt="FarmTech logo" width="44" height="36" />
                <div>
                    <div class="ft-brand-title">FarmTech</div>
                    <div class="ft-brand-sub">Smart Agriculture Platform</div>
                </div>
            </div>
            """
        )

        selected = current_page
        for page_key, label, icon in nav_items:
            is_active = page_key == current_page
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                selected = page_key

        _render_html(
            f"""
            <div class="ft-sidebar-footer">
                <img src="{SIDEBAR_FIELD_URI}" alt="Agricultural field landscape" />
                <div class="ft-sidebar-tagline">
                    <img src="{BRAND_LOGO_URI}" alt="" width="20" height="17" style="width:20px;flex-shrink:0;" />
                    <span>Smarter Farming, Greener Tomorrow</span>
                </div>
            </div>
            """
        )
    return selected


def render_page_header(title: str, subtitle: str, icon_key: str) -> None:
    """Render the dark rounded dashboard page header card."""
    icon_uri = HEADER_ICONS.get(icon_key, HEADER_ICONS["yield"])
    _render_html(
        f"""
        <div class="ft-page-header">
            <img src="{icon_uri}" alt="" />
            <div>
                <h1>{html.escape(title)}</h1>
                <p>{html.escape(subtitle)}</p>
            </div>
        </div>
        """
    )


def render_section_heading(title: str, icon_key: str) -> None:
    """Render a section heading with its matching icon."""
    icon_uri = SECTION_ICONS.get(icon_key, SECTION_ICONS["farmer"])
    _render_html(
        f"""
        <div class="ft-section-title">
            <img src="{icon_uri}" alt="" />
            <span>{html.escape(title)}</span>
        </div>
        """
    )


def render_weather_card(weather: dict[str, Any] | None, location: str | None = None) -> None:
    """Render the weather information badge using actual backend weather data when available."""
    if isinstance(weather, dict) and isinstance(weather.get("temperature"), (int, float)):
        temp = float(weather["temperature"])
        humidity = weather.get("humidity")
        rainfall = weather.get("rainfall")
        parts: list[str] = []
        if isinstance(humidity, (int, float)):
            parts.append(f"{humidity:.0f}% Humidity")
        if isinstance(rainfall, (int, float)):
            parts.append(f"{rainfall:.1f} mm Rain")
        condition_text = " · ".join(parts) if parts else "Live Weather API"
        temp_text = f"{temp:.1f}°C"
    else:
        temp_text = "Weather API"
        loc_clean = (location or "").strip()
        condition_text = f"Ready for {loc_clean}" if loc_clean else "Auto-fetched on submit"

    _render_html(
        f"""
        <div class="ft-weather-card">
            <img src="{WEATHER_SUN_ICON_URI}" alt="" />
            <div>
                <div class="ft-weather-temp">{html.escape(temp_text)}</div>
                <div class="ft-weather-desc">{html.escape(condition_text)}</div>
            </div>
        </div>
        """
    )


def show_recommendations(result: dict[str, Any]) -> None:
    recommendations = result.get("recommendations")
    if not isinstance(recommendations, list) or not recommendations:
        st.error("The recommendation service returned no crop recommendations.")
        return

    parsed: list[tuple[str, float]] = []
    for item in recommendations[:3]:
        crop = item.get("crop")
        confidence = item.get("confidence")
        if not isinstance(crop, str) or not isinstance(confidence, (int, float)):
            st.error("The recommendation service returned an invalid result.")
            return
        parsed.append((crop, float(confidence)))

    cards_html: list[str] = []
    for index, (crop, confidence) in enumerate(parsed, start=1):
        pct = min(max(confidence * 100.0, 0.0), 100.0)
        cards_html.append(
            f"""
            <div class="ft-rec-item">
                <div class="ft-rec-rank">Rank #{index}</div>
                <div class="ft-rec-crop">{html.escape(crop.title())}</div>
                <div class="ft-rec-conf">{confidence:.1%} match</div>
                <div class="ft-rec-bar-bg">
                    <div class="ft-rec-bar-fill" style="width: {pct:.1f}%;"></div>
                </div>
            </div>
            """
        )

    top_crop, top_conf = parsed[0]
    weather = result.get("weather")
    if isinstance(weather, dict) and isinstance(weather.get("temperature"), (int, float)):
        insight = (
            f"Top recommended crop is {top_crop.title()} ({top_conf:.1%}) under retrieved "
            f"weather of {weather.get('temperature', 0):.1f} °C and "
            f"{weather.get('humidity', 0):.0f}% humidity."
        )
    else:
        insight = (
            f"Top recommended crop is {top_crop.title()} ({top_conf:.1%}) based on your "
            "submitted soil nutrients, pH, season, and water source."
        )

    _render_html(
        f"""
        <div class="ft-result-card">
            <div class="ft-result-art">
                <img src="{RESULT_CROP_ART_URI}" alt="Crop recommendation illustration" />
            </div>
            <div class="ft-result-body">
                <div class="ft-result-top">
                    <div class="ft-result-label">
                        <span class="ft-check-badge">✓</span>
                        <span>Recommended Crops</span>
                    </div>
                </div>
                <div class="ft-rec-list">
                    {''.join(cards_html)}
                </div>
                <div class="ft-insights-title">💡 Result Insights</div>
                <p class="ft-insights-text">{html.escape(insight)}</p>
            </div>
        </div>
        """
    )


def show_yield_result(result: dict[str, Any]) -> None:
    prediction = result.get("predicted_yield")
    unit = result.get("unit", "tons/hectare")
    if not isinstance(prediction, (int, float)):
        st.error("The yield service returned an invalid result.")
        return

    r2_value = result.get("r2_score") if result.get("r2_score") is not None else result.get("r2")
    r2_badge = ""
    if isinstance(r2_value, (int, float)):
        r2_badge = f'<span class="ft-r2-pill">R² Score: {float(r2_value):.3f}</span>'

    weather = result.get("weather")
    if isinstance(weather, dict):
        insight_text = (
            f"Estimated production based on your crop, soil, and retrieved weather "
            f"({weather.get('temperature', 0):.1f} °C, {weather.get('humidity', 0):.0f}% humidity, "
            f"{weather.get('rainfall', 0):.1f} mm rainfall)."
        )
    else:
        insight_text = (
            "The estimated yield is calculated from your submitted soil, crop, and weather parameters."
        )

    _render_html(
        f"""
        <div class="ft-result-card">
            <div class="ft-result-art">
                <img src="{RESULT_YIELD_ART_URI}" alt="Crop yield growth illustration" />
            </div>
            <div class="ft-result-body">
                <div class="ft-result-top">
                    <div class="ft-result-label">
                        <span class="ft-check-badge">✓</span>
                        <span>Predicted Crop Yield</span>
                    </div>
                    {r2_badge}
                </div>
                <div class="ft-result-value">{prediction:.2f} {html.escape(str(unit))}</div>
                <div class="ft-insights-title">💡 Result Insights</div>
                <p class="ft-insights-text">{html.escape(insight_text)}</p>
            </div>
        </div>
        """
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

    banner_cls = "ft-status-healthy" if is_healthy else "ft-status-diseased"
    banner_msg = (
        f"✓ Status: {status} — No disease detected on {crop}"
        if is_healthy
        else f"⚠ Status: {status} — {crop} requires attention"
    )
    conf_pct = min(max(float(confidence) * 100.0, 0.0), 100.0)

    with st.container(border=True):
        _render_html(
            f"""
            <div class="ft-status-banner {banner_cls}">{html.escape(banner_msg)}</div>
            <div class="ft-result-top" style="margin-bottom: 0.45rem;">
                <div>
                    <div style="font-size:0.84rem;color:#94A3B8;">Detected Condition</div>
                    <div style="font-size:1.38rem;font-weight:700;color:#FFFFFF;">
                        {html.escape(crop)} — {html.escape(disease_name)}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.84rem;color:#94A3B8;">Confidence</div>
                    <div style="font-size:1.45rem;font-weight:800;color:#4ADE80;">{confidence:.1%}</div>
                </div>
            </div>
            <div class="ft-rec-bar-bg" style="height:8px;margin-bottom:0.95rem;">
                <div class="ft-rec-bar-fill" style="width:{conf_pct:.1f}%;"></div>
            </div>
            """
        )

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
