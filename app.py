"""
Stock chart app (Streamlit).

Fetches daily OHLCV from the Nasdaq.com public API and renders
candlesticks (day / week / month) in a SpaceX-inspired black UI.
"""

import html
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
TICKER_HISTORY_PATH = CACHE_DIR / "ticker_history.json"
TICKER_HISTORY_LIMIT = 10
TICKER_FAVORITES_PATH = CACHE_DIR / "ticker_favorites.json"
TICKER_FAVORITES_LIMIT = 30
DEFAULT_TICKER = "SPCX"
# Magnificent Seven (includes NVDA) + Anthropic — seeded when history is empty
DEFAULT_HISTORY = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "NVDA",
    "META",
    "TSLA",
    "ANT",
]
# Same Mag7 + ANT seed for the manual favorites sidebar when empty
DEFAULT_FAVORITES = list(DEFAULT_HISTORY)

# Public Nasdaq endpoints used by nasdaq.com quote pages
NASDAQ_HISTORICAL_URL = "https://api.nasdaq.com/api/quote/{ticker}/historical"
NASDAQ_EARNINGS_URL = "https://api.nasdaq.com/api/company/{ticker}/earnings-surprise"
NASDAQ_SUMMARY_URL = "https://api.nasdaq.com/api/quote/{ticker}/summary"
NASDAQ_PROFILE_URL = "https://api.nasdaq.com/api/company/{ticker}/company-profile"

# Browser-like headers (requests without these are often rejected)
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}

# SpaceX-inspired palette
COLOR_BG = "#000000"
COLOR_UP = "#FFFFFF"
COLOR_DOWN = "#6A6A6A"
COLOR_MA = "#B0B0B0"
COLOR_BB = "#5A5A5A"
COLOR_BB_FILL = "#FFFFFF"
COLOR_VOLUME_UP = "#3A3A3A"
COLOR_VOLUME_DOWN = "#1F1F1F"
COLOR_MUTED = "#7A7A7A"
COLOR_GRID = "#1A1A1A"
COLOR_AXIS = "#2A2A2A"
MA_WINDOW = 25
BB_WINDOW = 25
BB_STD = 2.0

INTERVAL_OPTIONS = {
    "Day": "D",
    "Week": "W",
    "Month": "M",
}
DEFAULT_OVERLAYS = ["MA 25", "Bollinger", "Volume"]

# Fetch enough daily history so MA25 is valid on weekly / monthly bars
HISTORY_YEARS = 3


def inject_styles() -> None:
    """Inject SpaceX-inspired black theme styles."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --sx-black: #000000;
  --sx-near-black: #050505;
  --sx-panel: #0A0A0A;
  --sx-white: #F5F5F5;
  --sx-muted: #7A7A7A;
  --sx-dim: #3A3A3A;
  --sx-line: #1F1F1F;
  --sx-font: 'Space Grotesk', sans-serif;
  --sx-mono: 'IBM Plex Mono', monospace;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
  background: var(--sx-black) !important;
  color: var(--sx-white) !important;
  font-family: var(--sx-font) !important;
}

[data-testid="stHeader"] {
  background: transparent !important;
  border-bottom: 1px solid var(--sx-line) !important;
}
/* Keep the sidebar reopen control; hide only deploy / chrome noise */
[data-testid="stDecoration"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] [data-testid="stAppDeployButton"],
[data-testid="stStatusWidget"],
[data-testid="stToolbarActions"] {
  display: none !important;
}
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"],
button[kind="headerNoPadding"] {
  visibility: visible !important;
  opacity: 1 !important;
  z-index: 1000000 !important;
  color: #F5F5F5 !important;
}
/* Chevron to reopen favorites when the sidebar is collapsed */
[data-testid="stSidebarCollapsedControl"] {
  position: fixed !important;
  left: 0.55rem !important;
  top: 0.7rem !important;
  background: #0A0A0A !important;
  border: 1px solid #2A2A2A !important;
  padding: 0.35rem !important;
}
.block-container {
  padding-top: 0.65rem !important;
  padding-bottom: 1.75rem !important;
  max-width: 960px !important;
}

.sx-topbar {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  border-bottom: 1px solid var(--sx-line);
  padding-bottom: 0.45rem;
  margin-bottom: 0.75rem;
  animation: sx-fade-in 0.7s ease both;
}
.sx-brand {
  font-family: var(--sx-font);
  font-weight: 600;
  font-size: 0.92rem;
  letter-spacing: 0.28em;
  text-transform: uppercase;
  color: var(--sx-white);
}
.sx-brand span {
  font-weight: 300;
  color: var(--sx-muted);
  letter-spacing: 0.22em;
}
.sx-mission {
  font-family: var(--sx-mono);
  font-size: 0.68rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-muted);
}

.sx-hero {
  margin: 0 0 0.65rem 0;
  animation: sx-rise 0.85s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.sx-ticker-row {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  margin-bottom: 0.35rem;
}
.sx-ticker-icon {
  width: 22px;
  height: 22px;
  object-fit: contain;
  flex-shrink: 0;
  background: #0A0A0A;
  border: 1px solid #1F1F1F;
}
.sx-ticker {
  font-family: var(--sx-font);
  font-weight: 500;
  font-size: 0.68rem;
  letter-spacing: 0.28em;
  text-transform: uppercase;
  color: var(--sx-muted);
}
.sx-price-row {
  display: flex;
  align-items: flex-end;
  gap: 1rem;
  flex-wrap: wrap;
}
.sx-price {
  font-family: var(--sx-mono);
  font-weight: 500;
  font-size: clamp(1.55rem, 3.8vw, 2.15rem);
  line-height: 1;
  letter-spacing: -0.02em;
  color: var(--sx-white);
}
.sx-delta {
  font-family: var(--sx-mono);
  font-size: 0.95rem;
  letter-spacing: 0.04em;
  padding-bottom: 0.35rem;
  color: var(--sx-muted);
}
.sx-delta.up { color: var(--sx-white); }
.sx-delta.down { color: var(--sx-muted); }
.sx-ma25 {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  padding-bottom: 0.35rem;
  margin-left: 0.35rem;
  border-left: 1px solid var(--sx-line);
  padding-left: 1.1rem;
}
.sx-ma25-label {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-dim);
}
.sx-ma25-value {
  font-family: var(--sx-mono);
  font-size: 0.95rem;
  letter-spacing: 0.04em;
  color: var(--sx-muted);
}
.sx-ma25-value.up { color: var(--sx-white); }
.sx-ma25-value.down { color: var(--sx-muted); }
.sx-subtitle {
  margin-top: 0.45rem;
  font-size: 0.68rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--sx-dim);
}

.sx-metrics {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0;
  border-top: 1px solid var(--sx-line);
  border-bottom: 1px solid var(--sx-line);
  margin: 0 0 1.5rem 0;
  animation: sx-fade-in 1s ease 0.15s both;
}
.sx-metric {
  padding: 1.1rem 0;
  border-right: 1px solid var(--sx-line);
}
.sx-metric:last-child { border-right: none; }
.sx-metric-label {
  font-family: var(--sx-mono);
  font-size: 0.62rem;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin-bottom: 0.45rem;
}
.sx-metric-value {
  font-family: var(--sx-mono);
  font-size: 1.05rem;
  color: var(--sx-white);
  letter-spacing: 0.02em;
}

.sx-chart-label {
  font-family: var(--sx-mono);
  font-size: 0.62rem;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin: 0.35rem 0 0.55rem 0;
  animation: sx-fade-in 1s ease 0.25s both;
}

.sx-company {
  animation: sx-fade-in 0.85s ease both;
}
.sx-company-name {
  font-family: var(--sx-font);
  font-weight: 500;
  font-size: 1.35rem;
  letter-spacing: 0.04em;
  color: var(--sx-white);
  margin: 0 0 0.45rem 0;
}
.sx-company-meta {
  font-family: var(--sx-mono);
  font-size: 0.68rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin: 0 0 1.1rem 0;
}
.sx-company-meta a {
  color: var(--sx-white);
  text-decoration: none;
  border-bottom: 1px solid var(--sx-dim);
}
.sx-company-desc {
  font-family: var(--sx-font);
  font-size: 0.92rem;
  line-height: 1.55;
  color: #C8C8C8;
  margin: 0 0 1.6rem 0;
  max-width: 42rem;
}
.sx-stat-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0;
  border: 1px solid var(--sx-line);
  margin: 0 0 1.75rem 0;
}
.sx-stat {
  padding: 0.95rem 1rem;
  border-right: 1px solid var(--sx-line);
  border-bottom: 1px solid var(--sx-line);
}
.sx-stat:nth-child(3n) { border-right: none; }
.sx-stat:nth-last-child(-n+3) { border-bottom: none; }
.sx-stat-label {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin-bottom: 0.4rem;
}
.sx-stat-value {
  font-family: var(--sx-mono);
  font-size: 0.92rem;
  color: var(--sx-white);
  letter-spacing: 0.02em;
  word-break: break-word;
}
@media (max-width: 720px) {
  .sx-stat-grid { grid-template-columns: repeat(2, 1fr); }
  .sx-stat:nth-child(3n) { border-right: 1px solid var(--sx-line); }
  .sx-stat:nth-child(2n) { border-right: none; }
  .sx-stat:nth-last-child(-n+3) { border-bottom: 1px solid var(--sx-line); }
  .sx-stat:nth-last-child(-n+2) { border-bottom: none; }
}
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
  animation: sx-fade-in 1.1s ease 0.3s both;
  border: 1px solid var(--sx-line);
  padding: 0.5rem 0.25rem 0.25rem;
  background: var(--sx-near-black);
}

.stTextInput label,
.stCheckbox label,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] {
  font-family: var(--sx-mono) !important;
  font-size: 0.62rem !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
}
.stTextInput input {
  background: var(--sx-panel) !important;
  color: var(--sx-white) !important;
  border: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  transition: border-color 0.25s ease, background 0.25s ease !important;
}
.stTextInput input:focus {
  border-color: var(--sx-white) !important;
  box-shadow: none !important;
  background: #000 !important;
}
/* Main Launch control — compact, black base */
.stButton > button {
  background: #0A0A0A !important;
  color: #C8C8C8 !important;
  border: 1px solid #2A2A2A !important;
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  font-weight: 500 !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  font-size: 0.62rem !important;
  padding: 0.35rem 0.75rem !important;
  min-height: 2rem !important;
  height: 2rem !important;
  transition: border-color 0.2s ease, color 0.2s ease, background 0.2s ease !important;
  transform: none !important;
}
.stButton > button:hover {
  background: #000000 !important;
  border-color: #F5F5F5 !important;
  color: #F5F5F5 !important;
  transform: none !important;
}
.stButton > button:focus { box-shadow: none !important; }

/* Compact ticker + Launch row */
div[data-testid="stHorizontalBlock"]:has(.stSelectbox) {
  margin-bottom: 0.25rem !important;
  gap: 0.45rem !important;
}

[data-testid="stCheckbox"] label p {
  font-family: var(--sx-mono) !important;
  font-size: 0.68rem !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
}

/* Chart control strip: interval + overlays */
.sx-controls-label {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin: 0 0 0.55rem 0;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSegmentedControl"]),
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPills"]) {
  margin: 0 0 0.75rem 0 !important;
  padding: 0 0 0.7rem 0;
  border-bottom: 1px solid var(--sx-line);
  animation: sx-fade-in 0.8s ease both;
}

/* Segmented control (Day / Week / Month) */
div[data-testid="stSegmentedControl"] [data-baseweb="button-group"],
div[data-testid="stSegmentedControl"] > div > div {
  gap: 0 !important;
  border: 1px solid var(--sx-dim) !important;
  background: #050505 !important;
}
div[data-testid="stSegmentedControl"] button {
  background: transparent !important;
  border: none !important;
  border-right: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  min-height: 2.15rem !important;
  padding: 0 1.05rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.66rem !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
  box-shadow: none !important;
}
div[data-testid="stSegmentedControl"] button:last-child {
  border-right: none !important;
}
div[data-testid="stSegmentedControl"] button[aria-checked="true"],
div[data-testid="stSegmentedControl"] button[kind="primary"] {
  background: #FFFFFF !important;
  color: #000000 !important;
}
div[data-testid="stSegmentedControl"] button:hover {
  color: var(--sx-white) !important;
}
div[data-testid="stSegmentedControl"] button[aria-checked="true"]:hover,
div[data-testid="stSegmentedControl"] button[kind="primary"]:hover {
  color: #000000 !important;
}

/* Overlay pills (MA / BB / Volume) */
div[data-testid="stPills"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stPills"] label {
  display: none !important;
}
div[data-testid="stPills"] > div > div {
  gap: 0.4rem !important;
  flex-wrap: wrap !important;
}
div[data-testid="stPills"] button {
  background: transparent !important;
  border: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  min-height: 2.15rem !important;
  padding: 0 0.85rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.66rem !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
  box-shadow: none !important;
}
div[data-testid="stPills"] button[aria-checked="true"],
div[data-testid="stPills"] button[kind="primary"] {
  border-color: var(--sx-white) !important;
  color: var(--sx-white) !important;
  background: #0C0C0C !important;
}
div[data-testid="stPills"] button:hover {
  border-color: #5A5A5A !important;
  color: var(--sx-white) !important;
}

[data-testid="stExpander"] {
  border: 1px solid var(--sx-line) !important;
  border-radius: 0 !important;
  background: var(--sx-near-black) !important;
}
[data-testid="stExpander"] summary {
  font-family: var(--sx-mono) !important;
  font-size: 0.68rem !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
}
[data-testid="stDataFrame"] { border: 1px solid var(--sx-line); }

/* Top-level tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0;
  border-bottom: 1px solid var(--sx-line);
  margin-bottom: 0.55rem;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  border-radius: 0 !important;
  padding: 0.45rem 0.9rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.62rem !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
}
.stTabs [aria-selected="true"] {
  color: var(--sx-white) !important;
  border-bottom: 1px solid var(--sx-white) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none;
}

/* History selectbox — compact */
.stSelectbox {
  margin-bottom: 0 !important;
}
.stSelectbox label {
  font-family: var(--sx-mono) !important;
  font-size: 0.55rem !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  color: var(--sx-dim) !important;
  margin-bottom: 0.2rem !important;
}
.stSelectbox div[data-baseweb="select"] > div {
  background: #050505 !important;
  border: 1px solid #2A2A2A !important;
  border-radius: 0 !important;
  min-height: 2rem !important;
  height: 2rem !important;
  padding-top: 0 !important;
  padding-bottom: 0 !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.72rem !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase !important;
  color: var(--sx-white) !important;
}
.stSelectbox div[data-baseweb="select"]:hover > div {
  border-color: #5A5A5A !important;
}

/* Favorites sidebar — quiet list, active tick, ghost remove */
section[data-testid="stSidebar"] {
  background: #030303 !important;
  border-right: 1px solid var(--sx-line) !important;
}
section[data-testid="stSidebar"] > div {
  background: #030303 !important;
  padding-top: 1.25rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding: 0.5rem 1rem 1.5rem 1rem !important;
}
section[data-testid="stSidebar"] .sx-side-brand {
  font-family: var(--sx-font);
  font-weight: 500;
  font-size: 0.72rem;
  letter-spacing: 0.28em;
  text-transform: uppercase;
  color: var(--sx-white);
  margin: 0 0 0.15rem 0;
}
section[data-testid="stSidebar"] .sx-side-brand span {
  font-weight: 300;
  color: var(--sx-muted);
}
section[data-testid="stSidebar"] .sx-side-caption {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin: 0 0 1.35rem 0;
  padding-bottom: 0.9rem;
  border-bottom: 1px solid var(--sx-line);
}
section[data-testid="stSidebar"] .sx-side-label {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.2em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin: 0.15rem 0 0.65rem 0;
}
section[data-testid="stSidebar"] .sx-side-empty {
  font-family: var(--sx-mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  color: var(--sx-dim);
  margin: 0.35rem 0 1rem 0;
}
section[data-testid="stSidebar"] .sx-fav-list {
  margin: 0 0 1.4rem 0;
}
section[data-testid="stSidebar"] div[data-testid="stHorizontalBlock"] {
  gap: 0.15rem !important;
  margin-bottom: 0.12rem !important;
}
section[data-testid="stSidebar"] .stButton > button {
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  min-height: 2rem !important;
  box-shadow: none !important;
  transform: none !important;
}
/* Symbol row */
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"] {
  background: transparent !important;
  color: #A8A8A8 !important;
  border: none !important;
  border-left: 2px solid transparent !important;
  font-weight: 400 !important;
  font-size: 0.72rem !important;
  justify-content: flex-start !important;
  padding: 0.35rem 0.55rem !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
section[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-primary"]:hover {
  color: var(--sx-white) !important;
  background: #0A0A0A !important;
}
section[data-testid="stSidebar"] .stButton > button.sx-fav-active,
section[data-testid="stSidebar"] button[kind="primary"][data-active="true"] {
  color: var(--sx-white) !important;
  border-left-color: var(--sx-white) !important;
  background: #0A0A0A !important;
}
/* Ghost remove */
section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
section[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-secondary"] {
  background: transparent !important;
  color: #3A3A3A !important;
  border: none !important;
  font-size: 0.7rem !important;
  padding: 0.35rem 0.2rem !important;
  min-width: 0 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] .stButton > button[data-testid="baseButton-secondary"]:hover {
  color: var(--sx-white) !important;
  background: transparent !important;
}
/* Add row */
section[data-testid="stSidebar"] .stTextInput input {
  background: transparent !important;
  color: var(--sx-white) !important;
  border: none !important;
  border-bottom: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  padding-left: 0 !important;
  min-height: 2rem !important;
}
section[data-testid="stSidebar"] .stTextInput input:focus {
  border-bottom-color: var(--sx-white) !important;
  box-shadow: none !important;
}
section[data-testid="stSidebar"] .sx-side-actions .stButton > button {
  border: none !important;
  border-bottom: 1px solid var(--sx-dim) !important;
  background: transparent !important;
  color: var(--sx-muted) !important;
  font-size: 0.62rem !important;
  letter-spacing: 0.16em !important;
  min-height: 2rem !important;
  padding: 0.35rem 0.4rem !important;
}
section[data-testid="stSidebar"] .sx-side-actions .stButton > button:hover {
  color: var(--sx-white) !important;
  border-bottom-color: var(--sx-white) !important;
}

.sx-footer {
  margin-top: 2.5rem;
  padding-top: 1rem;
  border-top: 1px solid var(--sx-line);
  font-family: var(--sx-mono);
  font-size: 0.62rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--sx-dim);
  animation: sx-fade-in 1.2s ease 0.4s both;
}
.sx-footer a {
  color: var(--sx-muted);
  text-decoration: none;
  border-bottom: 1px solid var(--sx-dim);
}

[data-testid="stAlert"] {
  background: var(--sx-panel) !important;
  border: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  color: var(--sx-white) !important;
}

@keyframes sx-fade-in {
  from { opacity: 0; }
  to { opacity: 1; }
}
@keyframes sx-rise {
  from { opacity: 0; transform: translateY(14px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 640px) {
  .sx-metrics { grid-template-columns: 1fr; }
  .sx-metric {
    border-right: none;
    border-bottom: 1px solid var(--sx-line);
    padding-left: 0;
  }
  .sx-metric:last-child { border-bottom: none; }
  .sx-topbar { flex-direction: column; gap: 0.5rem; }
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _parse_price(series: pd.Series) -> pd.Series:
    """Convert Nasdaq price strings like '$178.72' into floats."""
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )


def _parse_volume(series: pd.Series) -> pd.Series:
    """Convert Nasdaq volume strings like '34,402,410' into floats."""
    return (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .replace({"N/A": "0", "nan": "0", "": "0"})
        .astype(float)
    )


def _rows_to_dataframe(rows: list) -> pd.DataFrame:
    """Turn Nasdaq trade rows into a sorted OHLCV frame."""
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    for col in ("open", "high", "low", "close"):
        frame[col] = _parse_price(frame[col])
    frame["volume"] = _parse_volume(frame["volume"])
    return (
        frame[["date", "open", "high", "low", "close", "volume"]]
        .sort_values("date")
        .reset_index(drop=True)
    )


def _payload_to_dataframe(payload: dict, ticker: str) -> pd.DataFrame:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not data:
        raise ValueError(
            f"No data found for ticker '{ticker}'. Check the symbol and try again."
        )
    rows = (data.get("tradesTable") or {}).get("rows") or []
    if not rows:
        raise ValueError(
            f"Empty history for ticker '{ticker}'. Check the symbol."
        )
    return _rows_to_dataframe(rows)


def _load_cached_payload(ticker: str) -> dict:
    path = CACHE_DIR / f"{ticker}.json"
    if not path.exists():
        raise FileNotFoundError(path.name)
    return json.loads(path.read_text())


def _write_cache(ticker: str, payload: dict, suffix: str = "") -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{ticker}{suffix}.json"
    (CACHE_DIR / name).write_text(json.dumps(payload))


def _load_named_cache(name: str) -> dict:
    path = CACHE_DIR / name
    if not path.exists():
        raise FileNotFoundError(name)
    return json.loads(path.read_text())


def _nasdaq_get(url: str, params: Optional[Dict] = None) -> dict:
    """
    GET JSON from Nasdaq with browser-like headers.

    Tries system proxy settings first, then a direct connection.
    Uses a short timeout so the UI can fall back to cache quickly.
    """
    errors: List[Exception] = []
    # (connect timeout, read timeout) — fail fast for cache fallback
    timeout = (3.05, 10)

    for trust_env in (True, False):
        session = requests.Session()
        session.trust_env = trust_env
        try:
            response = session.get(
                url,
                params=params,
                headers=REQUEST_HEADERS,
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise requests.RequestException("Unexpected Nasdaq response type.")
            return payload
        except (requests.RequestException, ValueError) as exc:
            errors.append(exc)

    if errors:
        raise errors[-1]
    raise requests.RequestException("Unable to reach Nasdaq.")


def _load_market_cache(ticker: str) -> pd.DataFrame:
    """Load OHLCV from local cache or raise FileNotFoundError."""
    return _payload_to_dataframe(_load_cached_payload(ticker), ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(ticker: str, years: int = HISTORY_YEARS) -> pd.DataFrame:
    """
    Fetch trailing N-year daily OHLCV from Nasdaq.

    Returns a DataFrame sorted oldest → newest with columns:
    date, open, high, low, close, volume.
    Falls back to local cache when the live request fails.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Enter a ticker symbol.")

    today = date.today()
    from_date = today - timedelta(days=365 * years)

    params = {
        "assetclass": "stocks",
        "fromdate": from_date.isoformat(),
        "todate": today.isoformat(),
        "limit": max(400, 260 * years),
    }
    url = NASDAQ_HISTORICAL_URL.format(ticker=ticker)

    try:
        payload = _nasdaq_get(url, params=params)
        frame = _payload_to_dataframe(payload, ticker)
        try:
            _write_cache(ticker, payload)
        except OSError:
            pass
        return frame
    except (requests.RequestException, ValueError, KeyError, TypeError) as network_error:
        # Fall back to local cache when the network is blocked / times out
        try:
            return _load_market_cache(ticker)
        except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            raise requests.RequestException(
                f"Unable to reach Nasdaq for '{ticker}', and no local cache is available. "
                "Check your internet connection and try again."
            ) from network_error


def _labeled_value(node) -> str:
    """Extract a display string from Nasdaq {label,value} objects or plain values."""
    if node is None:
        return ""
    if isinstance(node, dict):
        value = node.get("value")
        if value is None:
            return ""
        return str(value).strip()
    return str(node).strip()


def _is_blank(value: str) -> bool:
    return (not value) or value.upper() in {"N/A", "NA", "—", "-", "NULL"}


def format_market_cap(raw: str) -> str:
    """Turn a digit string like '5023629995580' into '$5.02T' when possible."""
    if _is_blank(raw):
        return "—"
    digits = raw.replace(",", "").replace("$", "").strip()
    try:
        number = float(digits)
    except ValueError:
        return raw
    abs_n = abs(number)
    if abs_n >= 1e12:
        return f"${number / 1e12:.2f}T"
    if abs_n >= 1e9:
        return f"${number / 1e9:.2f}B"
    if abs_n >= 1e6:
        return f"${number / 1e6:.2f}M"
    return f"${number:,.0f}"


def format_volume(raw: str) -> str:
    """Compact share volume for the company stats grid."""
    if _is_blank(raw):
        return "—"
    digits = raw.replace(",", "").strip()
    try:
        number = float(digits)
    except ValueError:
        return raw
    if number >= 1e6:
        return f"{number / 1e6:.1f}M"
    if number >= 1e3:
        return f"{number / 1e3:.1f}K"
    return f"{number:,.0f}"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_earnings(ticker: str) -> pd.DataFrame:
    """Fetch recent earnings surprise rows from Nasdaq."""
    ticker = ticker.strip().upper()
    url = NASDAQ_EARNINGS_URL.format(ticker=ticker)
    cache_name = f"{ticker}_earnings.json"

    try:
        payload = _nasdaq_get(url)
        try:
            _write_cache(ticker, payload, suffix="_earnings")
        except OSError:
            pass
    except (requests.RequestException, ValueError):
        try:
            payload = _load_named_cache(cache_name)
        except (FileNotFoundError, json.JSONDecodeError):
            return pd.DataFrame(
                columns=["Fiscal Quarter", "Reported", "EPS", "Consensus", "Surprise %"]
            )

    table = ((payload.get("data") or {}).get("earningsSurpriseTable") or {})
    rows = table.get("rows") or []
    if not rows:
        return pd.DataFrame(
            columns=["Fiscal Quarter", "Reported", "EPS", "Consensus", "Surprise %"]
        )

    frame = pd.DataFrame(rows)
    frame = frame.rename(
        columns={
            "fiscalQtrEnd": "Fiscal Quarter",
            "dateReported": "Reported",
            "eps": "EPS",
            "consensusForecast": "Consensus",
            "percentageSurprise": "Surprise %",
        }
    )
    return frame[["Fiscal Quarter", "Reported", "EPS", "Consensus", "Surprise %"]]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_company_overview(ticker: str) -> Dict[str, str]:
    """
    Fetch a readable company overview from Nasdaq profile + summary.

    Returns plain strings ready for display (empty string when missing).
    """
    ticker = ticker.strip().upper()
    overview = {
        "name": "",
        "symbol": ticker,
        "sector": "",
        "industry": "",
        "region": "",
        "website": "",
        "description": "",
        "exchange": "",
        "market_cap": "",
        "previous_close": "",
        "week_52": "",
        "volume": "",
        "yield": "",
        "dividend": "",
        "one_yr_target": "",
    }

    # Profile (name, description, sector…)
    try:
        profile_payload = _nasdaq_get(NASDAQ_PROFILE_URL.format(ticker=ticker))
        try:
            _write_cache(ticker, profile_payload, suffix="_profile")
        except OSError:
            pass
    except (requests.RequestException, ValueError):
        try:
            profile_payload = _load_named_cache(f"{ticker}_profile.json")
        except (FileNotFoundError, json.JSONDecodeError):
            profile_payload = {}

    profile = (profile_payload or {}).get("data") or {}
    if isinstance(profile, dict):
        overview["name"] = _labeled_value(profile.get("CompanyName"))
        overview["sector"] = _labeled_value(profile.get("Sector")) or overview["sector"]
        overview["industry"] = _labeled_value(profile.get("Industry")) or overview["industry"]
        overview["region"] = _labeled_value(profile.get("Region"))
        overview["website"] = _labeled_value(profile.get("CompanyUrl"))
        overview["description"] = _labeled_value(profile.get("CompanyDescription"))

    # Summary (market cap, 52w, dividend, target…)
    try:
        summary_payload = _nasdaq_get(
            NASDAQ_SUMMARY_URL.format(ticker=ticker),
            params={"assetclass": "stocks"},
        )
        try:
            _write_cache(ticker, summary_payload, suffix="_summary")
        except OSError:
            pass
    except (requests.RequestException, ValueError):
        try:
            summary_payload = _load_named_cache(f"{ticker}_summary.json")
        except (FileNotFoundError, json.JSONDecodeError):
            summary_payload = {}

    summary = ((summary_payload or {}).get("data") or {}).get("summaryData") or {}
    if isinstance(summary, dict):
        overview["exchange"] = _labeled_value(summary.get("Exchange"))
        overview["sector"] = overview["sector"] or _labeled_value(summary.get("Sector"))
        overview["industry"] = overview["industry"] or _labeled_value(summary.get("Industry"))
        overview["market_cap"] = _labeled_value(summary.get("MarketCap"))
        overview["previous_close"] = _labeled_value(summary.get("PreviousClose"))
        overview["week_52"] = _labeled_value(summary.get("FiftTwoWeekHighLow"))
        overview["volume"] = _labeled_value(summary.get("ShareVolume"))
        overview["yield"] = _labeled_value(summary.get("Yield"))
        overview["dividend"] = _labeled_value(summary.get("AnnualizedDividend"))
        overview["one_yr_target"] = _labeled_value(summary.get("OneYrTarget"))

    return overview


def load_ticker_history() -> List[str]:
    """Load recent tickers; seed Magnificent Seven + ANT when empty."""
    cleaned: List[str] = []
    if TICKER_HISTORY_PATH.exists():
        try:
            data = json.loads(TICKER_HISTORY_PATH.read_text())
        except (OSError, json.JSONDecodeError):
            data = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip():
                    symbol = item.strip().upper()
                    if symbol not in cleaned:
                        cleaned.append(symbol)

    if not cleaned:
        cleaned = list(DEFAULT_HISTORY)
        _save_ticker_history(cleaned)

    return cleaned[:TICKER_HISTORY_LIMIT]


def _save_ticker_history(history: List[str]) -> None:
    """Persist the history list to disk."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        TICKER_HISTORY_PATH.write_text(json.dumps(history[:TICKER_HISTORY_LIMIT]))
    except OSError:
        pass


def remember_ticker(ticker: str) -> List[str]:
    """Prepend ticker to history and persist the newest 10 symbols."""
    symbol = ticker.strip().upper()
    if not symbol:
        return load_ticker_history()
    history = [symbol] + [t for t in load_ticker_history() if t != symbol]
    history = history[:TICKER_HISTORY_LIMIT]
    _save_ticker_history(history)
    return history


def forget_ticker(ticker: str) -> List[str]:
    """Remove one ticker from history and persist the rest."""
    symbol = ticker.strip().upper()
    history = [t for t in load_ticker_history() if t != symbol]
    _save_ticker_history(history)
    return history


def load_ticker_favorites() -> List[str]:
    """Load favorites; seed Mag7 + ANT when the file is missing/empty."""
    cleaned: List[str] = []
    if TICKER_FAVORITES_PATH.exists():
        try:
            data = json.loads(TICKER_FAVORITES_PATH.read_text())
        except (OSError, json.JSONDecodeError):
            data = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip():
                    symbol = item.strip().upper()
                    if symbol not in cleaned:
                        cleaned.append(symbol)

    if not cleaned:
        cleaned = list(DEFAULT_FAVORITES)
        _save_ticker_favorites(cleaned)

    return cleaned[:TICKER_FAVORITES_LIMIT]


def _save_ticker_favorites(favorites: List[str]) -> None:
    """Persist the favorites list to disk."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        TICKER_FAVORITES_PATH.write_text(
            json.dumps(favorites[:TICKER_FAVORITES_LIMIT])
        )
    except OSError:
        pass


def add_favorite(ticker: str) -> List[str]:
    """Append a ticker to favorites if missing (manual list, newest last)."""
    symbol = ticker.strip().upper()
    favorites = load_ticker_favorites()
    if not symbol or symbol in favorites:
        return favorites
    favorites = (favorites + [symbol])[:TICKER_FAVORITES_LIMIT]
    _save_ticker_favorites(favorites)
    return favorites


def remove_favorite(ticker: str) -> List[str]:
    """Remove one ticker from favorites and persist the rest."""
    symbol = ticker.strip().upper()
    favorites = [t for t in load_ticker_favorites() if t != symbol]
    _save_ticker_favorites(favorites)
    return favorites


def _normalize_ticker_input() -> None:
    """Uppercase whatever the user picked or typed in the ticker listbox."""
    value = st.session_state.get("ticker_input")
    if isinstance(value, str):
        st.session_state["ticker_input"] = value.strip().upper()


def build_ticker_options(history: List[str]) -> List[str]:
    """Build listbox choices: default + recent history (max 10, unique)."""
    options: List[str] = []
    for symbol in [DEFAULT_TICKER, *history]:
        symbol = symbol.strip().upper()
        if symbol and symbol not in options:
            options.append(symbol)
    return options[:TICKER_HISTORY_LIMIT]


def apply_forget_request() -> None:
    """Honor ?forget=TICKER from the selectbox ✕ control."""
    raw = st.query_params.get("forget")
    if not raw:
        return
    symbol = (raw if isinstance(raw, str) else str(raw)).strip().upper()
    try:
        del st.query_params["forget"]
    except KeyError:
        pass
    if not symbol:
        return
    remaining = forget_ticker(symbol)
    current = st.session_state.get("ticker_input")
    if isinstance(current, str) and current.strip().upper() == symbol:
        st.session_state["ticker_input"] = remaining[0] if remaining else DEFAULT_TICKER
    st.rerun()


def render_favorites_sidebar() -> None:
    """Left menu: list / select / add / remove favorite tickers."""
    favorites = load_ticker_favorites()
    current = st.session_state.get("ticker_input")
    current_symbol = (
        current.strip().upper() if isinstance(current, str) else DEFAULT_TICKER
    )

    with st.sidebar:
        st.markdown(
            (
                '<div class="sx-side-brand">ORBIT <span>/ CHART</span></div>'
                '<div class="sx-side-caption">Watchlist</div>'
                '<div class="sx-side-label">Favorites</div>'
            ),
            unsafe_allow_html=True,
        )

        if not favorites:
            st.markdown(
                '<div class="sx-side-empty">No favorites yet</div>',
                unsafe_allow_html=True,
            )
        else:
            for symbol in favorites:
                active = symbol == current_symbol
                col_sym, col_del = st.columns([5.2, 0.9], gap="small")
                with col_sym:
                    label = f"›  {symbol}" if active else symbol
                    if st.button(
                        label,
                        key=f"fav_pick_{symbol}",
                        use_container_width=True,
                        type="primary",
                    ):
                        st.session_state["ticker_input"] = symbol
                        st.rerun()
                with col_del:
                    if st.button(
                        "×",
                        key=f"fav_del_{symbol}",
                        use_container_width=True,
                        type="secondary",
                        help=f"Remove {symbol}",
                    ):
                        remove_favorite(symbol)
                        st.rerun()

        st.markdown(
            '<div class="sx-side-label" style="margin-top:1.5rem">Add symbol</div>',
            unsafe_allow_html=True,
        )
        draft = st.text_input(
            "Favorite ticker",
            key="favorite_draft",
            placeholder="TICKER",
            label_visibility="collapsed",
        )
        already = current_symbol in favorites
        col_add, col_cur = st.columns(2, gap="small")
        with col_add:
            if st.button("Add", use_container_width=True, type="secondary"):
                symbol = (draft or "").strip().upper()
                if symbol:
                    add_favorite(symbol)
                    st.session_state["favorite_draft"] = ""
                    st.rerun()
        with col_cur:
            if st.button(
                "Current",
                use_container_width=True,
                type="secondary",
                disabled=already or not current_symbol,
                help=(
                    f"{current_symbol} already saved"
                    if already
                    else f"Save {current_symbol}"
                ),
            ):
                add_favorite(current_symbol)
                st.rerun()

        # Soft-mark the active favorite row (left rule via injected class)
        if current_symbol:
            components.html(
                f"""
<script>
(function () {{
  const doc = window.parent.document;
  const side = doc.querySelector('section[data-testid="stSidebar"]');
  if (!side) return;
  side.querySelectorAll('button[kind="primary"], button[data-testid="baseButton-primary"]').forEach((btn) => {{
    const text = (btn.textContent || '').replace(/^›\\s*/, '').trim().toUpperCase();
    if (text === {json.dumps(current_symbol)}) {{
      btn.style.borderLeft = '2px solid #F5F5F5';
      btn.style.color = '#F5F5F5';
      btn.style.background = '#0A0A0A';
    }}
  }});
}})();
</script>
                """,
                height=0,
            )


def inject_selectbox_forget_buttons(history: List[str]) -> None:
    """Add a right-side ✕ to each history option inside the ticker listbox."""
    history_json = json.dumps([t.strip().upper() for t in history if t.strip()])
    css = """
li[role="option"].sx-opt-row {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  gap: 0.75rem !important;
}
button.sx-forget {
  flex: 0 0 auto;
  margin-left: auto;
  background: transparent !important;
  border: none !important;
  color: #7A7A7A !important;
  cursor: pointer;
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.78rem !important;
  line-height: 1;
  padding: 0.2rem 0.4rem !important;
  min-height: 0 !important;
  min-width: 0 !important;
}
button.sx-forget:hover {
  color: #F5F5F5 !important;
}
"""
    # Run in the parent page so ✕ can navigate (iframe sandbox blocks top nav).
    parent_js = f"""
window.__sxHistory = new Set({history_json});
(function () {{
  const doc = document;
  const win = window;
  if (!doc.getElementById("sx-forget-style")) {{
    const style = doc.createElement("style");
    style.id = "sx-forget-style";
    style.textContent = {json.dumps(css)};
    doc.head.appendChild(style);
  }}
  function optionLabel(opt) {{
    const clone = opt.cloneNode(true);
    clone.querySelectorAll(".sx-forget").forEach((node) => node.remove());
    return (clone.textContent || "").trim().toUpperCase();
  }}
  function wireForget(opt) {{
    const label = optionLabel(opt);
    const existing = opt.querySelector(".sx-forget");
    if (!win.__sxHistory.has(label)) {{
      if (existing) existing.remove();
      opt.classList.remove("sx-opt-row");
      return;
    }}
    if (existing) return;
    opt.classList.add("sx-opt-row");
    const btn = doc.createElement("button");
    btn.type = "button";
    btn.className = "sx-forget";
    btn.setAttribute("aria-label", "Remove " + label);
    btn.textContent = "✕";
    const go = (event) => {{
      event.preventDefault();
      event.stopPropagation();
      event.stopImmediatePropagation();
      const url = new URL(win.location.href);
      url.searchParams.set("forget", label);
      win.location.assign(url.toString());
    }};
    btn.addEventListener("pointerdown", go, true);
    btn.addEventListener("mousedown", go, true);
    btn.addEventListener("click", go, true);
    opt.appendChild(btn);
  }}
  function scan() {{
    doc.querySelectorAll('[role="option"]').forEach(wireForget);
  }}
  if (!win.__sxForgetInstalled) {{
    win.__sxForgetInstalled = true;
    const observer = new MutationObserver(scan);
    observer.observe(doc.body, {{ childList: true, subtree: true }});
  }}
  scan();
}})();
"""
    components.html(
        f"""
<script>
(function () {{
  const doc = window.parent.document;
  const script = doc.createElement("script");
  script.textContent = {json.dumps(parent_js)};
  doc.documentElement.appendChild(script);
  script.remove();
}})();
</script>
        """,
        height=0,
    )


def resample_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Aggregate daily OHLCV into week or month bars. 'D' returns daily as-is."""
    if interval == "D":
        return df.copy().reset_index(drop=True)

    rule = "W-FRI" if interval == "W" else "ME"
    indexed = df.set_index("date").sort_index()
    agg = indexed.resample(rule).agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna(subset=["open", "high", "low", "close"])
    return agg.reset_index()


def trim_display_window(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Keep a readable window: ~1Y daily, ~2Y weekly, ~3Y monthly."""
    if df.empty:
        return df
    end = df["date"].max()
    if interval == "D":
        start = end - pd.Timedelta(days=365)
    elif interval == "W":
        start = end - pd.Timedelta(days=365 * 2)
    else:
        start = end - pd.Timedelta(days=365 * 3)
    return df.loc[df["date"] >= start].reset_index(drop=True)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach MA25, Bollinger Bands, and MA25 deviation % on the bar series.

    ma25_dev = (close - ma25) / ma25 * 100
    """
    out = df.copy()
    out["ma25"] = out["close"].rolling(window=MA_WINDOW, min_periods=MA_WINDOW).mean()
    rolling = out["close"].rolling(window=BB_WINDOW, min_periods=BB_WINDOW)
    mid = rolling.mean()
    std = rolling.std(ddof=0)
    out["bb_mid"] = mid
    out["bb_upper"] = mid + BB_STD * std
    out["bb_lower"] = mid - BB_STD * std
    out["ma25_dev"] = ((out["close"] - out["ma25"]) / out["ma25"]) * 100.0
    out["direction"] = out["close"] >= out["open"]
    # Tiny body so doji candles still render
    body_top = out[["open", "close"]].max(axis=1)
    body_bot = out[["open", "close"]].min(axis=1)
    flat = (body_top - body_bot).abs() < 1e-9
    out["body_high"] = body_top.where(~flat, body_top + 1e-4)
    out["body_low"] = body_bot
    return out


PLOTLY_DRAW_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToAdd": [
        "drawline",
        "drawopenpath",
        "eraseshape",
    ],
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

# Company logos via FMP. Overrides cover tickers where the generic CDN is
# stale or the wordmark is unreadable at icon size (SPCX → SpaceX "X").
LOGO_CDN = "https://financialmodelingprep.com/image-stock/{ticker}.png"
ICON_OVERRIDES = {
    # Compact SpaceX mark (FMP serves a wordmark that collapses at 28px;
    # the old Nasdaq logo mirror still had Tuttle Capital's ETF icon).
    "SPCX": "https://s3-symbol-logo.tradingview.com/spacex.svg",
}


def resolve_ticker_icon(ticker: str) -> Optional[str]:
    """
    Return a candidate icon URL for the ticker.

    The browser hides the image via onerror when the file does not exist.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        return None
    if symbol in ICON_OVERRIDES:
        return ICON_OVERRIDES[symbol]
    return LOGO_CDN.format(ticker=symbol)

def build_chart(
    df: pd.DataFrame,
    *,
    show_ma25: bool,
    show_bb: bool,
    show_volume: bool,
) -> go.Figure:
    """
    Build an interactive Plotly candlestick chart.

    Line / freehand drawing tools are enabled in the mode bar.
    Hovering the chart (including near drawn lines) shows close + MA25 deviation
    for that date via a dedicated hover layer.
    """
    rows = 2 if show_volume else 1
    row_heights = [0.78, 0.22] if show_volume else [1.0]
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
    )

    # Candles (hover handled by the invisible probe layer below)
    fig.add_trace(
        go.Candlestick(
            x=df["date"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name="OHLC",
            increasing_line_color=COLOR_UP,
            increasing_fillcolor=COLOR_UP,
            decreasing_line_color=COLOR_DOWN,
            decreasing_fillcolor=COLOR_DOWN,
            whiskerwidth=0.4,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    if show_bb:
        bb = df.dropna(subset=["bb_upper", "bb_lower", "bb_mid"])
        if not bb.empty:
            fig.add_trace(
                go.Scatter(
                    x=bb["date"],
                    y=bb["bb_upper"],
                    name="BB Upper",
                    line=dict(color=COLOR_BB, width=1, dash="dot"),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=bb["date"],
                    y=bb["bb_lower"],
                    name="BB Lower",
                    line=dict(color=COLOR_BB, width=1, dash="dot"),
                    fill="tonexty",
                    fillcolor="rgba(255,255,255,0.06)",
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=bb["date"],
                    y=bb["bb_mid"],
                    name="BB Mid",
                    line=dict(color=COLOR_BB, width=1),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    if show_ma25:
        ma = df.dropna(subset=["ma25"])
        if not ma.empty:
            fig.add_trace(
                go.Scatter(
                    x=ma["date"],
                    y=ma["ma25"],
                    name="MA25",
                    line=dict(color=COLOR_MA, width=1.5),
                    hoverinfo="skip",
                ),
                row=1,
                col=1,
            )

    # Invisible probe on close prices — drives hover for drawn-line inspection
    # (x-unified hover still fires when the cursor is over a drawn shape at that date)
    probe_custom = []
    for _, row in df.iterrows():
        close_v = float(row["close"])
        ma_v = row["ma25"]
        dev_v = row["ma25_dev"]
        vol_v = float(row["volume"]) if pd.notna(row["volume"]) else 0.0
        probe_custom.append(
            [
                f"${close_v:,.2f}",
                f"{float(ma_v):.2f}" if pd.notna(ma_v) else "—",
                f"{float(dev_v):+.2f}%" if pd.notna(dev_v) else "—",
                f"{vol_v:,.0f}",
            ]
        )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["close"],
            mode="markers",
            name="Hover",
            marker=dict(size=14, opacity=0, color=COLOR_UP),
            customdata=probe_custom,
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "CLOSE: %{customdata[0]}<br>"
                "MA25: %{customdata[1]}<br>"
                "MA25 DEV: %{customdata[2]}<br>"
                "VOLUME: %{customdata[3]}"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    if show_volume:
        colors = [
            COLOR_VOLUME_UP if bool(up) else COLOR_VOLUME_DOWN
            for up in df["direction"].tolist()
        ]
        fig.add_trace(
            go.Bar(
                x=df["date"],
                y=df["volume"],
                name="Volume",
                marker_color=colors,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    fig.update_layout(
        height=560 if show_volume else 440,
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        font=dict(family="IBM Plex Mono, monospace", color=COLOR_MUTED, size=11),
        margin=dict(l=8, r=8, t=12, b=8),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=10, color=COLOR_MUTED),
        ),
        xaxis_rangeslider_visible=False,
        # Unified x hover: when cursor is on a drawn line, show that date's price / MA25 DEV
        hovermode="x unified",
        dragmode="pan",
        newshape=dict(
            line=dict(color="#FFFFFF", width=1.6),
            opacity=1,
            # Keep shapes above candles but allow x-unified hover from the probe
            layer="above",
        ),
    )

    axis_kwargs = dict(
        gridcolor=COLOR_GRID,
        zeroline=False,
        showline=True,
        linecolor=COLOR_AXIS,
        tickfont=dict(color=COLOR_MUTED, size=10),
        fixedrange=False,
        spikedash="solid",
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="#3A3A3A",
    )
    fig.update_xaxes(**axis_kwargs, showspikes=True)
    fig.update_yaxes(**axis_kwargs, title_text="", showspikes=True, row=1, col=1)
    if show_volume:
        fig.update_yaxes(
            gridcolor=COLOR_GRID,
            zeroline=False,
            showline=True,
            linecolor=COLOR_AXIS,
            tickfont=dict(color=COLOR_MUTED, size=10),
            fixedrange=False,
            title_text="",
            row=2,
            col=1,
        )
        fig.update_xaxes(rangeslider_visible=False, row=1, col=1)

    return fig


def render_header() -> None:
    st.markdown(
        """
<div class="sx-topbar">
  <div class="sx-brand">ORBIT <span>/ CHART</span></div>
  <div class="sx-mission">Telemetry · Candles</div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    ticker: str,
    last: float,
    change: float,
    change_pct: float,
    ma25_dev: Optional[float],
    icon_url: Optional[str] = None,
) -> None:
    direction = "up" if change >= 0 else "down"
    sign = "+" if change >= 0 else ""
    if ma25_dev is None or pd.isna(ma25_dev):
        ma25_value = "—"
        ma_dir = ""
    else:
        ma_sign = "+" if ma25_dev >= 0 else ""
        ma25_value = f"{ma_sign}{ma25_dev:.2f}%"
        ma_dir = "up" if ma25_dev >= 0 else "down"

    if icon_url:
        # Hide the image entirely when the CDN has no logo for this ticker
        icon_html = (
            f'<img class="sx-ticker-icon" src="{icon_url}" '
            f'alt="" width="28" height="28" '
            f'onerror="this.remove()" />'
        )
    else:
        icon_html = ""

    # Keep HTML flush-left so Markdown does not treat it as a code block
    st.markdown(
        (
            f'<div class="sx-hero">'
            f'<div class="sx-ticker-row">'
            f"{icon_html}"
            f'<div class="sx-ticker">{ticker}</div>'
            f"</div>"
            f'<div class="sx-price-row">'
            f'<div class="sx-price">${last:,.2f}</div>'
            f'<div class="sx-delta {direction}">{sign}{change:,.2f}  ({sign}{change_pct:.2f}%)</div>'
            f'<div class="sx-ma25">'
            f'<div class="sx-ma25-label">MA25 Dev</div>'
            f'<div class="sx-ma25-value {ma_dir}">{ma25_value}</div>'
            f"</div>"
            f"</div>"
            f'<div class="sx-subtitle">Latest close · daily MA25 deviation</div>'
            f"</div>"
        ),
        unsafe_allow_html=True,
    )


def render_company_tab(ticker: str) -> None:
    """Readable company overview: profile, key stats, then earnings."""
    try:
        overview = fetch_company_overview(ticker)
    except Exception as exc:  # noqa: BLE001
        overview = {
            "name": "",
            "symbol": ticker,
            "sector": "",
            "industry": "",
            "region": "",
            "website": "",
            "description": "",
            "exchange": "",
            "market_cap": "",
            "previous_close": "",
            "week_52": "",
            "volume": "",
            "yield": "",
            "dividend": "",
            "one_yr_target": "",
        }
        st.warning(f"Company profile partially unavailable: {exc}")

    name = html.escape(overview.get("name") or ticker)
    meta_bits = [
        html.escape(bit)
        for bit in (
            overview.get("exchange"),
            overview.get("sector"),
            overview.get("industry"),
            overview.get("region"),
        )
        if bit and not _is_blank(bit)
    ]
    website = (overview.get("website") or "").strip()
    if website and not website.startswith(("http://", "https://")):
        website = f"https://{website}"

    meta_html = " · ".join(meta_bits) if meta_bits else "—"
    if website and not _is_blank(website):
        meta_html = (
            f'{meta_html} · <a href="{html.escape(website, quote=True)}" '
            f'target="_blank" rel="noopener">Website</a>'
        )

    description = overview.get("description") or ""
    if len(description) > 520:
        description = description[:517].rstrip() + "…"
    description = html.escape(description)

    stats = [
        ("Market Cap", format_market_cap(overview.get("market_cap", ""))),
        ("Previous Close", overview.get("previous_close") or "—"),
        ("52-Week Range", overview.get("week_52") or "—"),
        ("Volume", format_volume(overview.get("volume", ""))),
        ("1Y Target", overview.get("one_yr_target") or "—"),
        (
            "Dividend / Yield",
            (
                "—"
                if _is_blank(overview.get("dividend", ""))
                and _is_blank(overview.get("yield", ""))
                else " / ".join(
                    part
                    for part in (
                        None
                        if _is_blank(overview.get("dividend", ""))
                        else overview.get("dividend"),
                        None
                        if _is_blank(overview.get("yield", ""))
                        else overview.get("yield"),
                    )
                    if part
                )
            ),
        ),
    ]
    stats = [
        (label, "—" if _is_blank(str(value)) else html.escape(str(value)))
        for label, value in stats
    ]

    stats_html = "".join(
        (
            f'<div class="sx-stat">'
            f'<div class="sx-stat-label">{label}</div>'
            f'<div class="sx-stat-value">{value}</div>'
            f"</div>"
        )
        for label, value in stats
    )

    desc_html = (
        f'<div class="sx-company-desc">{description}</div>'
        if description
        else ""
    )

    st.markdown(
        (
            f'<div class="sx-company">'
            f'<div class="sx-company-name">{name}</div>'
            f'<div class="sx-company-meta">{meta_html}</div>'
            f"{desc_html}"
            f'<div class="sx-chart-label">Key Figures</div>'
            f'<div class="sx-stat-grid">{stats_html}</div>'
            f"</div>"
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sx-chart-label">Earnings Surprise</div>',
        unsafe_allow_html=True,
    )
    try:
        earnings = fetch_earnings(ticker)
        if earnings.empty:
            st.info("No earnings data available.")
        else:
            st.dataframe(earnings, use_container_width=True, hide_index=True)
    except (requests.RequestException, FileNotFoundError, ValueError, KeyError) as exc:
        st.error(f"Unable to load earnings: {exc}")


def render_metrics(first: float, last: float, change: float) -> None:
    st.markdown(
        f"""
<div class="sx-metrics">
  <div class="sx-metric">
    <div class="sx-metric-label">Period Open</div>
    <div class="sx-metric-value">${first:,.2f}</div>
  </div>
  <div class="sx-metric">
    <div class="sx-metric-label">Latest Close</div>
    <div class="sx-metric-value">${last:,.2f}</div>
  </div>
  <div class="sx-metric">
    <div class="sx-metric-label">Net Change</div>
    <div class="sx-metric-value">${change:,.2f}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="ORBIT / CHART",
        page_icon="⬛",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    inject_styles()
    apply_forget_request()

    if "ticker_input" not in st.session_state:
        st.session_state["ticker_input"] = DEFAULT_TICKER
    # Persist overlay toggles across ticker changes / sidebar reruns
    if "chart_overlays" not in st.session_state:
        st.session_state["chart_overlays"] = list(DEFAULT_OVERLAYS)
    if "chart_interval" not in st.session_state:
        st.session_state["chart_interval"] = "Day"

    render_favorites_sidebar()
    render_header()

    history = load_ticker_history()
    options = build_ticker_options(history)

    if st.session_state["ticker_input"] not in options:
        # Keep a newly typed symbol visible in the list for this session
        options = [st.session_state["ticker_input"], *[o for o in options if o != st.session_state["ticker_input"]]]
        options = options[:TICKER_HISTORY_LIMIT]

    col_ticker, col_btn = st.columns([4.6, 0.85], vertical_alignment="bottom")
    with col_ticker:
        ticker = st.selectbox(
            "Ticker",
            options=options,
            key="ticker_input",
            help="Pick a recent ticker or type a new one. Open the list and click ✕ to remove history.",
            accept_new_options=True,
            on_change=_normalize_ticker_input,
        )
        ticker = (ticker or "").strip().upper()
    with col_btn:
        st.button("Launch", use_container_width=True, type="secondary")

    # ✕ on the right of each history row inside the selectbox dropdown
    inject_selectbox_forget_buttons(history)

    if not ticker:
        st.warning("Enter a ticker symbol.")
        return

    with st.spinner("ACQUIRING TELEMETRY…"):
        try:
            daily = fetch_market_data(ticker, years=HISTORY_YEARS)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            st.error(f"Nasdaq request failed (HTTP {status}). Retry shortly.")
            return
        except requests.RequestException as exc:
            st.error(f"Network error: {exc}")
            return
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 — surface unexpected errors cleanly
            st.error(f"Unexpected error: {exc}")
            return

    # Persist successful lookups for the History list
    remember_ticker(ticker)

    # Latest price + daily MA25 deviation (always based on daily bars)
    daily_ind = add_indicators(daily)
    last = float(daily_ind["close"].iloc[-1])
    # Compare latest close vs previous close for the hero delta
    prev = float(daily_ind["close"].iloc[-2]) if len(daily_ind) > 1 else last
    change = last - prev
    change_pct = (change / prev) * 100 if prev else 0.0
    ma25_series = daily_ind["ma25_dev"].dropna()
    ma25_dev = float(ma25_series.iloc[-1]) if not ma25_series.empty else None

    icon_url = resolve_ticker_icon(ticker)
    render_hero(ticker, last, change, change_pct, ma25_dev, icon_url=icon_url)

    tab_chart, tab_company = st.tabs(["Chart", "Company"])

    with tab_chart:
        overlay_options = list(DEFAULT_OVERLAYS)
        ctrl_interval, ctrl_overlays = st.columns([1, 1.35], gap="large")
        with ctrl_interval:
            st.markdown(
                '<div class="sx-controls-label">Interval</div>',
                unsafe_allow_html=True,
            )
            interval_label = st.segmented_control(
                "Interval",
                options=list(INTERVAL_OPTIONS.keys()),
                label_visibility="collapsed",
                key="chart_interval",
            )
        with ctrl_overlays:
            st.markdown(
                '<div class="sx-controls-label">Overlays</div>',
                unsafe_allow_html=True,
            )
            selected_overlays = st.pills(
                "Overlays",
                options=overlay_options,
                selection_mode="multi",
                label_visibility="collapsed",
                key="chart_overlays",
            )

        if not interval_label:
            interval_label = st.session_state.get("chart_interval") or "Day"
        # pills can briefly return None after a sidebar-driven ticker change
        if selected_overlays is None:
            selected_overlays = st.session_state.get("chart_overlays") or list(
                DEFAULT_OVERLAYS
            )
            st.session_state["chart_overlays"] = list(selected_overlays)
        interval = INTERVAL_OPTIONS[interval_label]
        selected = set(selected_overlays)
        show_ma25 = "MA 25" in selected
        show_bb = "Bollinger" in selected
        show_volume = "Volume" in selected

        bars = resample_ohlcv(daily, interval)
        bars = add_indicators(bars)
        df = trim_display_window(bars, interval)

        if df.empty:
            st.error("No bars available for this interval.")
        else:
            st.markdown(
                f'<div class="sx-chart-label">Price History · {interval_label} Candles'
                " · pan · draw from toolbar · hover for close / MA25 DEV</div>",
                unsafe_allow_html=True,
            )
            fig = build_chart(
                df,
                show_ma25=show_ma25,
                show_bb=show_bb,
                show_volume=show_volume,
            )
            st.plotly_chart(
                fig,
                use_container_width=True,
                config=PLOTLY_DRAW_CONFIG,
                key=f"chart_{ticker}_{interval}",
            )

            with st.expander("Raw Telemetry"):
                display = df[
                    [
                        "date",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "ma25",
                        "ma25_dev",
                        "bb_upper",
                        "bb_mid",
                        "bb_lower",
                    ]
                ].copy()
                display.columns = [
                    "DATE",
                    "OPEN",
                    "HIGH",
                    "LOW",
                    "CLOSE",
                    "VOLUME",
                    "MA25",
                    "MA25_DEV_%",
                    "BB_UPPER",
                    "BB_MID",
                    "BB_LOWER",
                ]
                st.dataframe(display, use_container_width=True, hide_index=True)

    with tab_company:
        render_company_tab(ticker)

    st.markdown(
        """
<div class="sx-footer">
  Source · <a href="https://www.nasdaq.com/" target="_blank" rel="noopener">Nasdaq.com</a>
  public API &nbsp;·&nbsp; Not investment advice
</div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
