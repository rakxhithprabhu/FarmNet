"""Theme styles and vector illustrations for the FarmTech Streamlit UI."""

from __future__ import annotations

import base64

import streamlit as st


def _svg_data_uri(svg: str) -> str:
    """Encode an inline SVG string into a base64 data URI for reliable Streamlit rendering."""
    encoded = base64.b64encode(svg.strip().encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


BRAND_LOGO_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 52" fill="none">
      <defs>
        <linearGradient id="leafA" x1="10" y1="44" x2="54" y2="6" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#16A34A"/>
          <stop offset="100%" stop-color="#4ADE80"/>
        </linearGradient>
        <linearGradient id="leafB" x1="6" y1="42" x2="34" y2="14" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#15803D"/>
          <stop offset="100%" stop-color="#22C55E"/>
        </linearGradient>
      </defs>
      <path d="M28 43C15 41 7 31 8 17C20 17 30 24 31 37C31 39 30 41 28 43Z" fill="url(#leafB)"/>
      <path d="M26 45C30 23 41 11 58 6C56 26 46 41 29 45H26Z" fill="url(#leafA)"/>
      <path d="M27 45C33 32 42 21 53 12" stroke="#0E141B" stroke-width="2" stroke-linecap="round" opacity="0.45"/>
    </svg>
    """
)

SIDEBAR_FIELD_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 200" fill="none">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="130" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#131A22"/>
          <stop offset="65%" stop-color="#1D2C3F"/>
          <stop offset="100%" stop-color="#273D52"/>
        </linearGradient>
        <linearGradient id="hillBack" x1="0" y1="75" x2="320" y2="120" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#1D3347"/>
          <stop offset="100%" stop-color="#25425A"/>
        </linearGradient>
        <linearGradient id="hillMid" x1="0" y1="95" x2="320" y2="130" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#1B3C39"/>
          <stop offset="100%" stop-color="#255446"/>
        </linearGradient>
        <linearGradient id="fieldGrad" x1="160" y1="108" x2="160" y2="200" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#2C6E42"/>
          <stop offset="100%" stop-color="#153B27"/>
        </linearGradient>
      </defs>
      <rect width="320" height="200" fill="url(#sky)"/>
      <!-- Soft clouds -->
      <path d="M26 70c8-9 24-9 32 0h12c7 0 12 4 12 10H16c0-6 4-10 10-10z" fill="#2A3E54" opacity="0.55"/>
      <path d="M230 62c9-10 28-10 37 0h14c7 0 13 5 13 11h-78c0-6 6-11 14-11z" fill="#2A3E54" opacity="0.5"/>
      <!-- Distant mountains -->
      <path d="M0 104 Q70 72 150 96 T320 88 V140 H0 Z" fill="url(#hillBack)"/>
      <path d="M0 118 Q95 92 205 110 T320 104 V150 H0 Z" fill="url(#hillMid)"/>
      <!-- Foreground cultivated field -->
      <path d="M0 124 Q120 106 320 116 V200 H0 Z" fill="url(#fieldGrad)"/>
      <!-- Perspective crop rows -->
      <g stroke="#4ADE80" stroke-linecap="round" opacity="0.55">
        <path d="M22 198 L138 120" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M62 198 L150 119" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M104 198 L162 118" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M148 198 L175 117" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M192 198 L188 117" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M236 198 L201 118" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M278 198 L214 119" stroke-width="3.2" stroke-dasharray="6 5"/>
        <path d="M316 198 L226 120" stroke-width="3.2" stroke-dasharray="6 5"/>
      </g>
      <!-- Horizon tractor -->
      <g transform="translate(185, 96)">
        <rect x="6" y="4" width="16" height="10" rx="2" fill="#D97706"/>
        <rect x="13" y="-1" width="9" height="7" rx="1.5" fill="#F59E0B"/>
        <rect x="15" y="1" width="5" height="4" rx="0.8" fill="#1E293B"/>
        <rect x="8" y="-1" width="2" height="5" fill="#475569"/>
        <circle cx="8" cy="14" r="3.5" fill="#0F172A" stroke="#64748B" stroke-width="1.2"/>
        <circle cx="19" cy="13" r="5" fill="#0F172A" stroke="#64748B" stroke-width="1.5"/>
      </g>
    </svg>
    """
)

HEADER_CHART_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
      <defs>
        <linearGradient id="barGrad" x1="0" y1="60" x2="64" y2="10" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#16A34A"/>
          <stop offset="100%" stop-color="#86EFAC"/>
        </linearGradient>
      </defs>
      <rect x="10" y="38" width="10" height="16" rx="2.5" fill="url(#barGrad)"/>
      <rect x="26" y="28" width="10" height="26" rx="2.5" fill="url(#barGrad)"/>
      <rect x="42" y="18" width="10" height="36" rx="2.5" fill="url(#barGrad)"/>
      <path d="M10 30 L26 21 L36 25 L54 10" stroke="#4ADE80" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M45 10 H54 V19" stroke="#4ADE80" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    """
)

HEADER_CROP_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
      <defs>
        <linearGradient id="cropGrad" x1="12" y1="54" x2="54" y2="10" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#16A34A"/>
          <stop offset="100%" stop-color="#4ADE80"/>
        </linearGradient>
      </defs>
      <path d="M32 54V26" stroke="#4ADE80" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M32 34C20 34 12 26 12 14C24 14 32 22 32 34Z" fill="url(#cropGrad)"/>
      <path d="M32 28C32 16 41 10 53 10C53 22 44 28 32 28Z" fill="#86EFAC"/>
      <path d="M18 54H46" stroke="#22C55E" stroke-width="3" stroke-linecap="round" opacity="0.6"/>
    </svg>
    """
)

HEADER_DISEASE_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
      <defs>
        <linearGradient id="shieldGrad" x1="14" y1="10" x2="50" y2="56" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#4ADE80"/>
          <stop offset="100%" stop-color="#16A34A"/>
        </linearGradient>
      </defs>
      <path d="M32 8L50 15V31C50 43 42 52 32 56C22 52 14 43 14 31V15L32 8Z" fill="#132A21" stroke="url(#shieldGrad)" stroke-width="3"/>
      <path d="M24 38C25 27 32 21 41 19C40 29 34 36 24 38Z" fill="url(#shieldGrad)"/>
      <path d="M24 38L36 25" stroke="#0E141B" stroke-width="2" stroke-linecap="round" opacity="0.5"/>
    </svg>
    """
)

HEADER_HOME_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" fill="none">
      <path d="M10 30L32 12L54 30V52H38V38H26V52H10V30Z" fill="#132A21" stroke="#4ADE80" stroke-width="3" stroke-linejoin="round"/>
      <path d="M32 22C26 22 23 27 25 32C30 32 34 27 32 22Z" fill="#4ADE80"/>
    </svg>
    """
)

FARMER_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none">
      <circle cx="16" cy="14" r="5" fill="#FDBA74"/>
      <path d="M7 11C10 7 22 7 25 11H7Z" fill="#EAB308"/>
      <path d="M5 11.5H27" stroke="#CA8A04" stroke-width="2.2" stroke-linecap="round"/>
      <path d="M7 28C7 22.5 11 19 16 19C21 19 25 22.5 25 28H7Z" fill="#16A34A"/>
      <path d="M12 19.5V28M20 19.5V28" stroke="#1E3A8A" stroke-width="2.2"/>
    </svg>
    """
)

WEATHER_API_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none">
      <circle cx="12" cy="12" r="5" fill="#FACC15"/>
      <path d="M12 4V6M12 18V20M4 12H6M18 12H20M6.3 6.3L7.8 7.8M16.2 16.2L17.7 17.7" stroke="#FACC15" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M11 23H24C26.2 23 28 21.2 28 19C28 17 26.5 15.3 24.5 15.1C23.8 12.2 21.2 10 18 10C14.7 10 12 12.7 12 16C9.8 16.2 8 18 8 20.2C8 21.8 9.3 23 11 23Z" fill="#E2E8F0"/>
    </svg>
    """
)

WEATHER_SUN_ICON_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">
      <circle cx="18" cy="18" r="7" fill="#FACC15"/>
      <path d="M18 4V8M18 28V32M4 18H8M28 18H32M8.1 8.1L10.9 10.9M25.1 25.1L27.9 27.9M27.9 8.1L25.1 10.9M10.9 25.1L8.1 27.9" stroke="#FACC15" stroke-width="2.2" stroke-linecap="round"/>
    </svg>
    """
)

RESULT_YIELD_ART_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 150" fill="none">
      <defs>
        <radialGradient id="glow" cx="50%" cy="45%" r="50%">
          <stop offset="0%" stop-color="#22C55E" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#0E1820" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="resBar" x1="0" y1="115" x2="140" y2="20" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#16A34A"/>
          <stop offset="100%" stop-color="#6EE7B7"/>
        </linearGradient>
      </defs>
      <rect width="180" height="150" rx="14" fill="#0B1915"/>
      <circle cx="90" cy="70" r="68" fill="url(#glow)"/>
      <!-- Rising chart bars -->
      <rect x="64" y="82" width="16" height="32" rx="3" fill="url(#resBar)" opacity="0.85"/>
      <rect x="88" y="66" width="16" height="48" rx="3" fill="url(#resBar)" opacity="0.92"/>
      <rect x="112" y="48" width="16" height="66" rx="3" fill="url(#resBar)"/>
      <path d="M56 76 C78 68, 98 54, 134 26" stroke="#4ADE80" stroke-width="4" stroke-linecap="round"/>
      <path d="M122 25 L136 24 L133 38" stroke="#4ADE80" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Crop shoots foreground -->
      <path d="M22 146 C26 112, 34 86, 48 64 C44 92, 42 120, 44 146 Z" fill="#16A34A"/>
      <path d="M40 146 C46 106, 58 84, 72 72 C64 98, 58 122, 60 146 Z" fill="#22C55E"/>
      <path d="M58 146 C66 116, 78 96, 94 86 C84 108, 76 128, 78 146 Z" fill="#4ADE80"/>
      <path d="M18 146 C18 126, 12 108, 4 94 C18 106, 28 124, 30 146 Z" fill="#15803D"/>
      <path d="M84 146 C92 122, 106 104, 122 98 C110 116, 102 132, 104 146 Z" fill="#22C55E" opacity="0.9"/>
    </svg>
    """
)

RESULT_CROP_ART_URI = _svg_data_uri(
    """
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 150" fill="none">
      <rect width="180" height="150" rx="14" fill="#0B1915"/>
      <circle cx="90" cy="70" r="60" fill="#22C55E" opacity="0.12"/>
      <path d="M90 136V54" stroke="#4ADE80" stroke-width="5" stroke-linecap="round"/>
      <path d="M90 88C60 88 42 70 42 42C70 42 90 60 90 88Z" fill="#16A34A"/>
      <path d="M90 74C90 46 110 28 138 28C138 56 120 74 90 74Z" fill="#4ADE80"/>
      <path d="M90 112C68 112 56 100 56 80C76 80 90 92 90 112Z" fill="#22C55E"/>
      <path d="M52 136H128" stroke="#4ADE80" stroke-width="4" stroke-linecap="round" opacity="0.7"/>
    </svg>
    """
)

HEADER_ICONS = {
    "yield": HEADER_CHART_ICON_URI,
    "crop": HEADER_CROP_ICON_URI,
    "disease": HEADER_DISEASE_ICON_URI,
    "home": HEADER_HOME_ICON_URI,
}

SECTION_ICONS = {
    "farmer": FARMER_ICON_URI,
    "weather": WEATHER_API_ICON_URI,
    "leaf": BRAND_LOGO_URI,
    "chart": HEADER_CHART_ICON_URI,
}


def inject_theme_css() -> None:
    """Inject the dark navy/emerald FarmTech dashboard CSS."""
    st.markdown(
        """
        <style>
        :root {
            --bg-canvas: #0B1117;
            --bg-sidebar: #131A22;
            --bg-card: #151D27;
            --bg-input: #1E2733;
            --border-subtle: #243140;
            --border-green: rgba(52, 211, 153, 0.28);
            --accent-green: #22C55E;
            --accent-bright: #34D86A;
            --text-primary: #F1F5F9;
            --text-muted: #94A3B8;
        }

        .stApp {
            background: radial-gradient(circle at top right, #111C28 0%, #0B1117 55%);
            color: var(--text-primary);
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* Keep main content well-proportioned */
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1180px;
        }

        /* Fixed dark sidebar */
        section[data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
            min-width: 260px;
            max-width: 278px;
        }

        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 1.2rem;
            padding-bottom: 0.75rem;
        }

        section[data-testid="stSidebar"] .stMarkdown,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span {
            color: var(--text-primary);
        }

        /* Sidebar navigation buttons */
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            border-radius: 10px;
            padding: 0.68rem 0.95rem;
            font-size: 0.94rem;
            font-weight: 500;
            border: 1px solid transparent;
            transition: all 0.16s ease;
            box-shadow: none;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"] {
            background: transparent;
            color: #CBD5E1;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="secondary"]:hover,
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(255, 255, 255, 0.05);
            color: #FFFFFF;
        }

        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"],
        section[data-testid="stSidebar"] div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(90deg, rgba(34, 197, 94, 0.28) 0%, rgba(34, 197, 94, 0.08) 100%);
            color: #FFFFFF;
            font-weight: 600;
            border-left: 3.5px solid #2ADE6C;
            border-radius: 0 10px 10px 0;
        }

        /* Card containers (forms & bordered containers) */
        div[data-testid="stForm"],
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-card);
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            padding: 1.25rem 1.35rem !important;
        }

        /* Inputs & selects */
        div[data-testid="stNumberInput"] label,
        div[data-testid="stSelectbox"] label,
        div[data-testid="stTextInput"] label,
        div[data-testid="stFileUploader"] label {
            color: #CBD5E1 !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
        }

        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextInput"] input {
            background-color: var(--bg-input) !important;
            color: #F8FAFC !important;
            border: 1px solid #2C394A !important;
            border-radius: 9px !important;
        }

        div[data-testid="stNumberInput"] button {
            background-color: #253040 !important;
            color: #CBD5E1 !important;
            border-color: #2C394A !important;
        }

        div[data-baseweb="select"] > div {
            background-color: var(--bg-input) !important;
            border: 1px solid #2C394A !important;
            border-radius: 9px !important;
            color: #F8FAFC !important;
        }

        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg {
            color: #F8FAFC !important;
            fill: #CBD5E1 !important;
        }

        div[data-testid="stFileUploader"] section {
            background-color: #19222E !important;
            border: 1px dashed #314256 !important;
            border-radius: 12px !important;
        }

        div[data-testid="stFileUploader"] section * {
            color: #CBD5E1 !important;
        }

        /* Primary action buttons (green gradient) */
        div[data-testid="stFormSubmitButton"] > button,
        .main div[data-testid="stButton"] > button[kind="primary"],
        .main div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(90deg, #1EB854 0%, #34D86A 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.58rem 1.45rem !important;
            font-weight: 600 !important;
            font-size: 0.96rem !important;
            box-shadow: 0 6px 20px rgba(34, 197, 94, 0.25) !important;
            transition: transform 0.14s ease, box-shadow 0.14s ease !important;
        }

        div[data-testid="stFormSubmitButton"] > button:hover,
        .main div[data-testid="stButton"] > button[kind="primary"]:hover,
        .main div[data-testid="stButton"] > button[data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 24px rgba(52, 216, 106, 0.36) !important;
        }

        /* Secondary action buttons in main area */
        .main div[data-testid="stButton"] > button[kind="secondary"],
        .main div[data-testid="stButton"] > button[data-testid="stBaseButton-secondary"] {
            background: #1C2634 !important;
            color: #E2E8F0 !important;
            border: 1px solid #2D3C4E !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }

        /* Custom HTML dashboard cards */
        .ft-brand {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 0.2rem 0.35rem 1.15rem 0.35rem;
        }
        .ft-brand-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.1;
            margin: 0;
        }
        .ft-brand-sub {
            font-size: 0.78rem;
            color: #94A3B8;
            margin-top: 3px;
        }
        .ft-sidebar-footer {
            margin-top: 1.4rem;
            border-radius: 14px;
            overflow: hidden;
            background: #101720;
            border: 1px solid #202C3A;
        }
        .ft-sidebar-footer img {
            width: 100%;
            display: block;
        }
        .ft-sidebar-tagline {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 0.72rem 0.85rem;
            font-size: 0.83rem;
            color: #CBD5E1;
            line-height: 1.3;
            background: #121A24;
        }

        .ft-page-header {
            display: flex;
            align-items: center;
            gap: 18px;
            background: linear-gradient(135deg, #17202B 0%, #131B24 100%);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 1.25rem 1.55rem;
            margin-bottom: 1.15rem;
        }
        .ft-page-header img {
            width: 52px;
            height: 52px;
            flex-shrink: 0;
        }
        .ft-page-header h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .ft-page-header p {
            margin: 0.25rem 0 0 0;
            font-size: 0.94rem;
            color: #94A3B8;
        }

        .ft-section-title {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.08rem;
            font-weight: 600;
            color: #F8FAFC;
            margin: 0.15rem 0 0.75rem 0;
        }
        .ft-section-title img {
            width: 26px;
            height: 26px;
        }

        .ft-weather-card {
            display: flex;
            align-items: center;
            gap: 12px;
            background: #1A232F;
            border: 1px solid #2A3848;
            border-radius: 11px;
            padding: 0.58rem 0.9rem;
            margin-top: 1.65rem;
            min-height: 46px;
        }
        .ft-weather-card img {
            width: 30px;
            height: 30px;
            flex-shrink: 0;
        }
        .ft-weather-temp {
            font-size: 1.05rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.15;
        }
        .ft-weather-desc {
            font-size: 0.78rem;
            color: #94A3B8;
            line-height: 1.2;
        }

        .ft-result-card {
            display: flex;
            align-items: center;
            gap: 22px;
            background: linear-gradient(135deg, #10251D 0%, #0E1720 55%, #11241C 100%);
            border: 1px solid var(--border-green);
            border-radius: 16px;
            padding: 1.3rem 1.5rem;
            margin-top: 1.15rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
        }
        .ft-result-art {
            width: 158px;
            flex-shrink: 0;
            border-radius: 12px;
            overflow: hidden;
        }
        .ft-result-art img {
            width: 100%;
            display: block;
        }
        .ft-result-body {
            flex: 1;
            min-width: 0;
        }
        .ft-result-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }
        .ft-result-label {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-size: 1.03rem;
            font-weight: 600;
            color: #E2E8F0;
        }
        .ft-check-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background: #22C55E;
            color: #08130D;
            font-weight: 800;
            font-size: 0.78rem;
        }
        .ft-r2-pill {
            background: rgba(34, 197, 94, 0.16);
            border: 1px solid rgba(74, 222, 128, 0.38);
            color: #86EFAC;
            font-size: 0.86rem;
            font-weight: 600;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
        }
        .ft-result-value {
            font-size: 2.35rem;
            font-weight: 800;
            color: #4ADE80;
            letter-spacing: -0.02em;
            margin: 0.35rem 0 0.7rem 0;
            line-height: 1.1;
        }
        .ft-insights-title {
            display: flex;
            align-items: center;
            gap: 7px;
            font-size: 0.95rem;
            font-weight: 600;
            color: #F8FAFC;
            margin-bottom: 0.25rem;
        }
        .ft-insights-text {
            font-size: 0.9rem;
            color: #CBD5E1;
            line-height: 1.45;
            margin: 0;
        }

        .ft-rec-list {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin: 0.65rem 0 0.8rem 0;
        }
        .ft-rec-item {
            background: rgba(15, 25, 34, 0.78);
            border: 1px solid rgba(52, 211, 153, 0.22);
            border-radius: 12px;
            padding: 0.78rem 0.95rem;
        }
        .ft-rec-rank {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #86EFAC;
            font-weight: 600;
        }
        .ft-rec-crop {
            font-size: 1.18rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 0.2rem 0 0.15rem 0;
        }
        .ft-rec-conf {
            font-size: 0.92rem;
            font-weight: 600;
            color: #4ADE80;
        }
        .ft-rec-bar-bg {
            height: 6px;
            background: #1F2D3B;
            border-radius: 999px;
            margin-top: 0.45rem;
            overflow: hidden;
        }
        .ft-rec-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #16A34A, #4ADE80);
            border-radius: 999px;
        }

        .ft-home-card {
            background: #151D27;
            border: 1px solid var(--border-subtle);
            border-radius: 15px;
            padding: 1.25rem;
            margin-bottom: 0.85rem;
            min-height: 145px;
        }
        .ft-home-card h3 {
            margin: 0.45rem 0 0.35rem 0;
            font-size: 1.12rem;
            color: #FFFFFF;
        }
        .ft-home-card p {
            margin: 0;
            font-size: 0.89rem;
            color: #94A3B8;
            line-height: 1.45;
        }

        .ft-status-banner {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 0.75rem;
        }
        .ft-status-healthy {
            background: rgba(34, 197, 94, 0.16);
            border: 1px solid rgba(74, 222, 128, 0.4);
            color: #86EFAC;
        }
        .ft-status-diseased {
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.4);
            color: #FDE68A;
        }

        /* Responsive adjustments for tablet and mobile */
        @media (max-width: 900px) {
            .main .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
            .ft-result-card {
                flex-direction: column;
                align-items: flex-start;
            }
            .ft-result-art {
                width: 120px;
            }
            .ft-rec-list {
                grid-template-columns: 1fr;
            }
            .ft-weather-card {
                margin-top: 0.4rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
