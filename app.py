"""
Stock chart app (Streamlit).

Fetches daily OHLCV from the Nasdaq.com public API and renders
candlesticks (day / week / month) in a SpaceX-inspired black UI.
"""

import html
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

import numpy as np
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
# Mag7 + SPCX (under TSLA) + Anthropic — seeded when favorites are empty
DEFAULT_FAVORITES = [
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "NVDA",
    "META",
    "TSLA",
    "SPCX",
    "ANT",
]

# Public Nasdaq endpoints used by nasdaq.com quote pages
NASDAQ_HISTORICAL_URL = "https://api.nasdaq.com/api/quote/{ticker}/historical"
NASDAQ_EARNINGS_URL = "https://api.nasdaq.com/api/company/{ticker}/earnings-surprise"
NASDAQ_SUMMARY_URL = "https://api.nasdaq.com/api/quote/{ticker}/summary"
NASDAQ_PROFILE_URL = "https://api.nasdaq.com/api/company/{ticker}/company-profile"
NASDAQ_REVENUE_URL = "https://api.nasdaq.com/api/company/{ticker}/revenue"
NASDAQ_EARNINGS_FORECAST_URL = (
    "https://api.nasdaq.com/api/analyst/{ticker}/earnings-forecast"
)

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
# Red family — fast = bright, slow = deep
COLOR_MA5 = "#FF8B7A"
COLOR_MA25 = "#E85D5D"
COLOR_MA75 = "#9A2E2E"
COLOR_MA = COLOR_MA25  # alias for older references
COLOR_BB = "#5A5A5A"
COLOR_BB_FILL = "#FFFFFF"
COLOR_VOLUME_UP = "#3A3A3A"
COLOR_VOLUME_DOWN = "#1F1F1F"
COLOR_RSI = "#C8C8C8"
COLOR_RSI_GUIDE = "#3A3A3A"
COLOR_MUTED = "#7A7A7A"
COLOR_GRID = "#1A1A1A"
COLOR_AXIS = "#2A2A2A"
MA_FAST_WINDOW = 5
MA_WINDOW = 25
MA_SLOW_WINDOW = 75
BB_WINDOW = 25
BB_STD = 2.0
RSI_WINDOW = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
MACD_CROSS_LOOKBACK = 3
PRICE_MA_LOOKBACK = 3
WEEK52_WINDOW = 252
GAP_MIN_PCT = 0.01
CROSS_LOOKBACK = 20
BB_SQUEEZE_LOOKBACK = 60
VOLUME_MEDIAN_WINDOW = 20
SWING_ORDER = 5

INTERVAL_OPTIONS = {
    "Day": "D",
    "Week": "W",
    "Month": "M",
}
DEFAULT_OVERLAYS = ["MA 5", "MA 25", "MA 75", "Bollinger"]
OVERLAY_OPTIONS = ["MA 5", "MA 25", "MA 75", "Bollinger"]

VIEW_MODE_CHART = "chart"
VIEW_MODE_HEATMAP = "heatmap"
# Bull / bear for heatmap fill (matches CSS --sx-bull / --sx-bear)
COLOR_BULL = "#3DCF8E"
COLOR_BEAR = "#E85D5D"
COLOR_HEAT_NEUTRAL = "#2A2A2A"
# Minimum treemap weight so ticker + day-% labels stay readable
HEATMAP_SIZE_FLOOR_FRAC = 0.045

# Trailing daily history for all chart intervals (Day / Week / Month).
HISTORY_YEARS = 2


class HeatmapSignal(TypedDict):
    title: str
    tone: str  # bull | bear | neutral


class HeatmapCell(TypedDict):
    ticker: str
    change_pct: Optional[float]
    market_cap: Optional[float]
    size: float
    cap_label: str
    signals: List[HeatmapSignal]


# Max signal chips drawn inside a treemap cell
HEATMAP_SIGNAL_DISPLAY_MAX = 3


def format_heatmap_signal_chip(signal: HeatmapSignal) -> str:
    """
    Compact in-cell chip. Tone is shown by mark (text stays white in treemap):
    ▲ bull · ▼ bear · ◆ caution/neutral.
    """
    tone = signal.get("tone") or "neutral"
    if tone == "bull":
        mark = "▲"
    elif tone == "bear":
        mark = "▼"
    else:
        mark = "◆"
    title = (signal.get("title") or "").strip()
    return f"[{mark}{title}]"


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
  --sx-bull: #3DCF8E;
  --sx-bear: #E85D5D;
  --sx-warn: #E0B44A;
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
  border-bottom: none !important;
  box-shadow: none !important;
}
/* Loading: one orbit spinner only (hide Streamlit's native icon + toolbar run) */
[data-testid="stStatusWidget"],
[data-testid="stStatusWidget"] *,
.stStatusWidget,
[data-testid="stStatusWidgetRunningIcon"],
[data-testid="stStatusWidgetRunningManIcon"] {
  display: none !important;
  visibility: hidden !important;
  opacity: 0 !important;
  pointer-events: none !important;
  width: 0 !important;
  height: 0 !important;
  overflow: hidden !important;
}
[data-testid="stSpinner"] {
  display: flex !important;
  align-items: center !important;
  gap: 0.85rem !important;
  padding: 1.35rem 0.25rem !important;
  animation: sx-fade-in 0.35s ease both;
}
[data-testid="stSpinner"] > div {
  display: flex !important;
  align-items: center !important;
  gap: 0.85rem !important;
}
/* Drop Streamlit's built-in spinner graphic so only our ::before spins */
[data-testid="stSpinner"] svg,
[data-testid="stSpinner"] img,
[data-testid="stSpinner"] > div > *:first-child:not([data-testid="stMarkdownContainer"]):not(p):not(small) {
  display: none !important;
  visibility: hidden !important;
  width: 0 !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
  opacity: 0 !important;
}
[data-testid="stSpinner"] > div::before {
  content: "";
  width: 1.15rem;
  height: 1.15rem;
  flex-shrink: 0;
  border-radius: 50%;
  border: 1.5px solid var(--sx-dim);
  border-top-color: var(--sx-white);
  border-right-color: #8A8A8A;
  animation: sx-orbit 0.85s linear infinite;
  box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.03);
}
[data-testid="stSpinner"] small,
[data-testid="stSpinner"] p,
[data-testid="stSpinner"] span,
[data-testid="stSpinner"] [data-testid="stMarkdownContainer"] p {
  font-family: var(--sx-mono) !important;
  font-size: 0.68rem !important;
  letter-spacing: 0.2em !important;
  text-transform: uppercase !important;
  color: var(--sx-muted) !important;
  margin: 0 !important;
  animation: sx-pulse-dim 1.4s ease-in-out infinite;
}
/* Keep the sidebar reopen control; hide only deploy / chrome noise */
[data-testid="stDecoration"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stToolbar"] [data-testid="stAppDeployButton"],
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
  margin: 0;
  animation: sx-rise 0.85s cubic-bezier(0.16, 1, 0.3, 1) both;
}
.sx-hero-main {
  min-width: 0;
  margin: 0 0 0.55rem 0;
}
div[data-testid="stHorizontalBlock"]:has(.sx-hero-main) {
  margin: 0 0 0.55rem 0 !important;
  gap: 2rem !important;
  align-items: start !important;
}
/* Keep the Signals rail hugged to the right edge */
div[data-testid="stHorizontalBlock"]:has(.sx-hero-main) > div:last-child {
  display: flex !important;
  justify-content: flex-end !important;
}
div[data-testid="stHorizontalBlock"]:has(.sx-hero-main) > div:last-child > div {
  width: 100%;
  max-width: 13.5rem;
  margin-left: auto;
}
.sx-ticker-row {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  margin-bottom: 0.45rem;
  flex-wrap: wrap;
}
.sx-ticker-icon-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 42px;
  height: 42px;
  flex-shrink: 0;
  background: #0A0A0A;
  border: 1px solid #1F1F1F;
  overflow: hidden;
}
.sx-ticker-icon-wrap img.sx-ticker-icon,
img.sx-ticker-icon {
  width: 42px !important;
  height: 42px !important;
  max-width: none !important;
  max-height: none !important;
  min-width: 42px !important;
  min-height: 42px !important;
  object-fit: fill !important;
  object-position: center !important;
  display: block !important;
  image-rendering: auto;
}
.sx-company-title {
  font-family: var(--sx-font);
  font-weight: 500;
  font-size: clamp(0.95rem, 2.2vw, 1.15rem);
  letter-spacing: 0.02em;
  color: var(--sx-white);
  line-height: 1.15;
}
.sx-ticker-code {
  font-family: var(--sx-mono);
  font-weight: 400;
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--sx-muted);
  white-space: nowrap;
}
.sx-price-row {
  display: flex;
  align-items: flex-end;
  gap: 0.85rem;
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
  padding-bottom: 0.3rem;
  color: var(--sx-muted);
}
.sx-delta.up { color: var(--sx-white); }
.sx-delta.down { color: var(--sx-muted); }
.sx-ma25 {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
  padding-bottom: 0.3rem;
  margin-left: 0.2rem;
  border-left: 1px solid var(--sx-line);
  padding-left: 0.9rem;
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
  margin-top: 0.35rem;
  font-size: 0.62rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--sx-dim);
}

/* Signals — right rail beside price */
.sx-hero-signals {
  border-left: 1px solid var(--sx-line);
  padding: 0.15rem 0 0 1.1rem;
  min-width: 0;
  text-align: left;
}
/* Signals label + help icon on one line */
div[data-testid="stHorizontalBlock"]:has(.sx-signals-title) {
  flex-wrap: nowrap !important;
  gap: 0.3rem !important;
  align-items: center !important;
  justify-content: flex-end !important;
  margin: 0 0 0.25rem 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(.sx-signals-title) > div:nth-child(1) {
  flex: 1 1 auto !important;
}
div[data-testid="stHorizontalBlock"]:has(.sx-signals-title) > div:nth-child(2) {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}
div[data-testid="stHorizontalBlock"]:has(.sx-signals-title) > div:nth-child(3) {
  flex: 0 0 16px !important;
  width: 16px !important;
  min-width: 16px !important;
}
.sx-signals-title {
  font-family: var(--sx-mono);
  font-size: 0.5rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin: 0;
  padding-left: 0;
  border-left: none;
  line-height: 1;
  white-space: nowrap;
  text-align: right;
}
.sx-sig-help-mark {
  display: none;
}
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton {
  margin: 0 !important;
}
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton > button,
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton > button:hover,
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton > button:focus {
  background: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  box-shadow: none !important;
  min-width: 16px !important;
  width: 16px !important;
  min-height: 16px !important;
  height: 16px !important;
  padding: 0 !important;
  color: #3A3A3A !important;
  letter-spacing: 0 !important;
  text-transform: none !important;
  font-size: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  transform: none !important;
}
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton > button:hover {
  color: rgba(250, 250, 250, 0.7) !important;
}
div[data-testid="stElementContainer"]:has(.sx-sig-help-mark) + div[data-testid="stElementContainer"] .stButton > button svg {
  width: 16px;
  height: 16px;
  display: block;
  flex-shrink: 0;
}
.sx-signal-row {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 0.28rem;
}
.sx-signal {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--sx-dim);
  line-height: 1.2;
}
.sx-signal.is-on.tone-bull { color: var(--sx-bull); }
.sx-signal.is-on.tone-bear { color: var(--sx-bear); }
.sx-signal.is-on.tone-neutral { color: var(--sx-warn); }
.sx-lamp {
  width: 0.4rem;
  height: 0.4rem;
  border-radius: 50%;
  background: #1A1A1A;
  box-shadow: none;
  flex-shrink: 0;
}
.sx-signal.is-on.tone-bull .sx-lamp {
  background: var(--sx-bull);
  box-shadow: 0 0 7px rgba(61, 207, 142, 0.45);
}
.sx-signal.is-on.tone-bear .sx-lamp {
  background: var(--sx-bear);
  box-shadow: 0 0 7px rgba(232, 93, 93, 0.4);
}
.sx-signal.is-on.tone-neutral .sx-lamp {
  background: var(--sx-warn);
  box-shadow: 0 0 7px rgba(224, 180, 74, 0.4);
}
.sx-signal-empty {
  font-family: var(--sx-mono);
  font-size: 0.55rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--sx-dim);
}
.sx-signal-note {
  margin-top: 0.2rem;
  font-family: var(--sx-mono);
  font-size: 0.52rem;
  letter-spacing: 0.04em;
  color: var(--sx-muted);
  line-height: 1.35;
  max-width: 13rem;
}
@media (max-width: 640px) {
  .sx-hero-signals {
    border-left: none;
    border-top: 1px solid var(--sx-line);
    padding-left: 0;
    padding-top: 0.65rem;
  }
  .sx-signal-row {
    flex-direction: row;
    flex-wrap: wrap;
    gap: 0.35rem 0.7rem;
  }
  .sx-signal-note {
    max-width: none;
  }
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
  font-size: 0.55rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin: 0.15rem 0 0.35rem 0;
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
.sx-fin-card {
  border: 1px solid var(--sx-line);
  padding: 1rem 1.05rem 1.15rem;
  margin: 0 0 1.75rem 0;
  background: var(--sx-near-black);
}
.sx-fin-head {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 0.75rem 1rem;
  margin: 0 0 1rem 0;
  padding-bottom: 0.9rem;
  border-bottom: 1px solid var(--sx-line);
}
.sx-fin-kpi-label {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin-bottom: 0.35rem;
}
.sx-fin-kpi-value {
  font-family: var(--sx-mono);
  font-size: 1.05rem;
  color: var(--sx-white);
  letter-spacing: 0.02em;
}
.sx-fin-kpi-sub {
  font-family: var(--sx-mono);
  font-size: 0.68rem;
  color: var(--sx-muted);
  margin-top: 0.25rem;
}
.sx-fin-outlook {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 0.85rem 1.25rem;
  margin: 1rem 0 0.55rem 0;
  padding-top: 0.95rem;
  border-top: 1px solid var(--sx-line);
}
.sx-fin-outlook-block {
  min-width: 0;
}
.sx-fin-outlook-title {
  font-family: var(--sx-mono);
  font-size: 0.62rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin-bottom: 0.45rem;
}
.sx-fin-outlook-row {
  font-family: var(--sx-mono);
  font-size: 0.82rem;
  color: var(--sx-white);
  margin: 0.2rem 0;
}
.sx-fin-outlook-row span {
  color: var(--sx-dim);
  margin-right: 0.45rem;
}
.sx-fin-note {
  font-family: var(--sx-mono) !important;
  font-size: 0.5rem !important;
  line-height: 1.35 !important;
  letter-spacing: 0.03em;
  color: #5A5A5A !important;
  opacity: 0.75;
  margin: 0.55rem 0 0 0 !important;
  font-weight: 400 !important;
}
@media (max-width: 720px) {
  .sx-stat-grid { grid-template-columns: repeat(2, 1fr); }
  .sx-stat:nth-child(3n) { border-right: 1px solid var(--sx-line); }
  .sx-stat:nth-child(2n) { border-right: none; }
  .sx-stat:nth-last-child(-n+3) { border-bottom: 1px solid var(--sx-line); }
  .sx-stat:nth-last-child(-n+2) { border-bottom: none; }
  .sx-fin-head,
  .sx-fin-outlook { grid-template-columns: 1fr; }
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
/* Launch (and other chrome buttons) — keep Signals help icon out of this */
div[data-testid="stHorizontalBlock"]:has(.stSelectbox) .stButton > button,
div[data-testid="stSidebar"] .stButton > button {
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
div[data-testid="stHorizontalBlock"]:has(.stSelectbox) .stButton > button:hover,
div[data-testid="stSidebar"] .stButton > button:hover {
  background: #000000 !important;
  border-color: #F5F5F5 !important;
  color: #F5F5F5 !important;
  transform: none !important;
}
div[data-testid="stHorizontalBlock"]:has(.stSelectbox) .stButton > button:focus,
div[data-testid="stSidebar"] .stButton > button:focus {
  box-shadow: none !important;
}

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

/* Chart control strip: interval + overlays (compact so chart sits higher) */
.sx-controls-label {
  font-family: var(--sx-mono);
  font-size: 0.5rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--sx-dim);
  margin: 0 0 0.28rem 0;
  line-height: 1;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSegmentedControl"]),
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPills"]) {
  margin: 0 0 0.4rem 0 !important;
  padding: 0 0 0.4rem 0;
  border-bottom: 1px solid var(--sx-line);
  animation: sx-fade-in 0.8s ease both;
  gap: 0.75rem !important;
  align-items: end !important;
}
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSegmentedControl"]) > div,
div[data-testid="stHorizontalBlock"]:has(div[data-testid="stPills"]) > div {
  gap: 0 !important;
}

/* Segmented control (Day / Week / Month) */
div[data-testid="stSegmentedControl"] {
  margin-bottom: 0 !important;
}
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
  min-height: 1.55rem !important;
  height: 1.55rem !important;
  padding: 0 0.7rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.55rem !important;
  letter-spacing: 0.12em !important;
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

/* Overlay pills (MA / BB) */
div[data-testid="stPills"] {
  margin-bottom: 0 !important;
}
div[data-testid="stPills"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stPills"] label {
  display: none !important;
}
div[data-testid="stPills"] > div > div {
  gap: 0.28rem !important;
  flex-wrap: wrap !important;
}
div[data-testid="stPills"] button {
  background: transparent !important;
  border: 1px solid var(--sx-dim) !important;
  border-radius: 0 !important;
  min-height: 1.55rem !important;
  height: 1.55rem !important;
  padding: 0 0.55rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.55rem !important;
  letter-spacing: 0.1em !important;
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
  margin-bottom: 0.35rem;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  border-radius: 0 !important;
  padding: 0.35rem 0.75rem !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.58rem !important;
  letter-spacing: 0.14em !important;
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

/* Favorites sidebar — narrow rail (~5-letter tickers) */
section[data-testid="stSidebar"] {
  background: #030303 !important;
  border-right: 1px solid var(--sx-line) !important;
  min-width: 9.75rem !important;
  width: 9.75rem !important;
  max-width: 9.75rem !important;
}
section[data-testid="stSidebar"] > div {
  background: #030303 !important;
  padding-top: 0.7rem !important;
  width: 9.75rem !important;
  min-width: 9.75rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.3rem 0.55rem 1rem 0.55rem !important;
}
section[data-testid="stSidebar"] .sx-side-empty {
  font-family: var(--sx-mono);
  font-size: 0.58rem;
  letter-spacing: 0.06em;
  color: var(--sx-dim);
  margin: 0.35rem 0 0.75rem 0;
}
/* Favorites: markdown head + following layout wrapper = one row */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) {
  margin: 0 !important;
  padding: 0 !important;
}
section[data-testid="stSidebar"] .sx-fav-head {
  display: flex;
  align-items: center;
  gap: 0.28rem;
  margin: 0;
  padding: 0.4rem 0 0 0.15rem;
  min-height: 1.2rem;
  border-left: 2px solid transparent;
  pointer-events: none;
}
section[data-testid="stSidebar"] .sx-fav-head.is-active {
  border-left-color: #F5F5F5;
}
section[data-testid="stSidebar"] .sx-fav-grip {
  pointer-events: auto;
  cursor: grab;
  user-select: none;
  -webkit-user-select: none;
  font-family: var(--sx-mono);
  font-size: 0.72rem;
  line-height: 1;
  letter-spacing: -0.08em;
  color: #4A4A4A;
  padding: 0.15rem 0.1rem;
  flex-shrink: 0;
}
section[data-testid="stSidebar"] .sx-fav-grip:hover {
  color: #A8A8A8;
}
section[data-testid="stSidebar"] .sx-fav-grip:active,
section[data-testid="stSidebar"] .sx-fav-unit-dragging .sx-fav-grip {
  cursor: grabbing;
  color: #F5F5F5;
}
section[data-testid="stSidebar"] .sx-fav-unit-dragging {
  opacity: 0.4;
}
section[data-testid="stSidebar"] .sx-fav-drop-before {
  box-shadow: inset 0 2px 0 #F5F5F5;
}
section[data-testid="stSidebar"] .sx-fav-icon {
  width: 20px;
  height: 20px;
  object-fit: contain;
  background: #0A0A0A;
  border: 1px solid #1F1F1F;
  filter: grayscale(1) contrast(1.05) brightness(0.95);
  pointer-events: none;
}
section[data-testid="stSidebar"] .sx-fav-icon-empty {
  display: inline-block;
  width: 20px;
  height: 20px;
  border: none;
  background: transparent;
}
section[data-testid="stSidebar"] .sx-fav-head.is-active .sx-fav-icon {
  filter: none;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] {
  margin: -1.55rem 0 0.18rem 0 !important;
  padding: 0 0 0.18rem 0 !important;
  border-left: 2px solid transparent;
  background: transparent;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head.is-active) + [data-testid="stLayoutWrapper"] {
  border-left-color: #F5F5F5;
  background: #0A0A0A;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"]:hover {
  background: #0A0A0A;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stHorizontalBlock"] {
  gap: 0.05rem !important;
  align-items: center !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"] {
  padding: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] .stButton {
  margin: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] button[kind="tertiary"],
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] button[data-testid="baseButton-tertiary"],
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] .stButton button {
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  text-transform: uppercase !important;
  min-height: 2.1rem !important;
  height: 2.1rem !important;
  box-shadow: none !important;
  transform: none !important;
  background: transparent !important;
  border: none !important;
  padding: 0.2rem 0.2rem !important;
}
/* Ticker codes — readable size (button + inner markdown p) */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button p,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button [data-testid="stMarkdownContainer"] p {
  color: #A8A8A8 !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.78rem !important;
  letter-spacing: 0.04em !important;
  line-height: 1.15 !important;
  margin: 0 !important;
  white-space: nowrap !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button {
  justify-content: flex-start !important;
  width: 100% !important;
  padding-left: 2.55rem !important;
  cursor: grab !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button:active {
  cursor: grabbing !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head.is-active) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head.is-active) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:first-child button p,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"]:hover [data-testid="stColumn"]:first-child button,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"]:hover [data-testid="stColumn"]:first-child button p {
  color: #F5F5F5 !important;
}
/* ✕: CSS hover + JS reinforces visibility */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button p,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button [data-testid="stMarkdownContainer"] p {
  color: #5A5A5A !important;
  font-family: var(--sx-mono) !important;
  font-size: 0.88rem !important;
  letter-spacing: 0 !important;
  margin: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button {
  visibility: hidden !important;
  pointer-events: none !important;
  min-width: 1.45rem !important;
  justify-content: center !important;
  transition: color 0.12s ease !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"]:hover [data-testid="stColumn"]:last-child button {
  visibility: visible !important;
  pointer-events: auto !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button:hover,
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.sx-fav-head) + [data-testid="stLayoutWrapper"] [data-testid="stColumn"]:last-child button:hover p {
  color: #F5F5F5 !important;
}
/* Add current */
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .stButton > button[kind="secondary"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .stButton > button[data-testid="baseButton-secondary"] {
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  min-height: 2rem !important;
  box-shadow: none !important;
  transform: none !important;
  background: transparent !important;
  color: var(--sx-muted) !important;
  border: none !important;
  border-bottom: 1px solid #2A2A2A !important;
  font-size: 0.6rem !important;
  padding: 0.4rem 0.15rem !important;
  justify-content: flex-start !important;
  margin-top: 0.55rem !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .stButton > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .stButton > button[data-testid="baseButton-secondary"]:hover {
  color: var(--sx-white) !important;
  border-bottom-color: var(--sx-white) !important;
  background: transparent !important;
}
/* Heatmap toggle — simple outline; never fill white */
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap {
  margin: 0 0 0.75rem 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button[kind="secondary"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button[kind="primary"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button[data-testid="baseButton-secondary"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button[data-testid="baseButton-primary"] {
  border-radius: 0 !important;
  font-family: var(--sx-mono) !important;
  letter-spacing: 0.16em !important;
  text-transform: uppercase !important;
  min-height: 2rem !important;
  box-shadow: none !important;
  transform: none !important;
  width: 100% !important;
  font-size: 0.62rem !important;
  justify-content: center !important;
  background: #000000 !important;
  background-color: #000000 !important;
  color: #F5F5F5 !important;
  border: 1px solid #3A3A3A !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button p,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button span,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button div {
  color: #F5F5F5 !important;
  background: transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button:hover,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button:focus {
  background: #000000 !important;
  background-color: #000000 !important;
  color: #F5F5F5 !important;
  border-color: #F5F5F5 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button:hover p,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button:hover span,
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] .st-key-view_heatmap .stButton > button:focus p {
  color: #F5F5F5 !important;
}
.sx-heat-head {
  font-family: var(--sx-mono);
  font-size: 0.62rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--sx-muted);
  margin: 0 0 0.85rem 0;
}
.sx-heat-head strong {
  color: var(--sx-white);
  font-weight: 500;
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
@keyframes sx-orbit {
  to { transform: rotate(360deg); }
}
@keyframes sx-pulse-dim {
  0%, 100% { opacity: 0.45; }
  50% { opacity: 1; }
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
    # (connect timeout, read timeout) — allow slower historical pulls
    timeout = (5.0, 25)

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


def _nasdaq_soft_error(payload: dict) -> str:
    """Extract Nasdaq soft-failure text (HTTP 200 + data:null)."""
    status = (payload or {}).get("status") or {}
    messages = status.get("bCodeMessage") or []
    if isinstance(messages, list):
        for item in messages:
            if isinstance(item, dict):
                text = str(item.get("errorMessage") or "").strip()
                if text:
                    return text
    return ""


def _load_market_cache(ticker: str) -> pd.DataFrame:
    """Load OHLCV from local cache or raise FileNotFoundError."""
    return _payload_to_dataframe(_load_cached_payload(ticker), ticker)


def _fetch_market_payload(ticker: str, years: int) -> dict:
    """Request one historical window; raise if Nasdaq returns empty/soft-error."""
    today = date.today()
    params = {
        "assetclass": "stocks",
        "fromdate": (today - timedelta(days=365 * years)).isoformat(),
        "todate": today.isoformat(),
        "limit": max(400, 260 * years),
    }
    payload = _nasdaq_get(NASDAQ_HISTORICAL_URL.format(ticker=ticker), params=params)
    soft = _nasdaq_soft_error(payload)
    data = payload.get("data") if isinstance(payload, dict) else None
    rows = ((data or {}).get("tradesTable") or {}).get("rows") if isinstance(data, dict) else None
    if not data or not rows:
        detail = soft or "empty historical payload"
        raise requests.RequestException(
            f"Nasdaq returned no history for '{ticker}' ({years}Y): {detail}"
        )
    return payload


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_market_data(ticker: str, years: int = HISTORY_YEARS) -> pd.DataFrame:
    """
    Fetch trailing N-year daily OHLCV from Nasdaq (default 2Y).

    Returns a DataFrame sorted oldest → newest with columns:
    date, open, high, low, close, volume.
    Falls back to local cache when the live request fails.
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise ValueError("Enter a ticker symbol.")

    try:
        payload = _fetch_market_payload(ticker, max(1, years))
        frame = _payload_to_dataframe(payload, ticker)
        try:
            _write_cache(ticker, payload)
        except OSError:
            pass
        return frame
    except (requests.RequestException, ValueError, KeyError, TypeError) as network_error:
        try:
            return _load_market_cache(ticker)
        except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            raise requests.RequestException(
                f"Unable to load market data for '{ticker}'. "
                "Nasdaq returned no usable history and no local cache is available."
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


def parse_market_cap(raw: str) -> Optional[float]:
    """Parse Nasdaq / overview market-cap strings into a float USD value."""
    if _is_blank(raw):
        return None
    text = raw.replace(",", "").replace("$", "").strip().upper()
    mult = 1.0
    if text.endswith("T"):
        mult = 1e12
        text = text[:-1].strip()
    elif text.endswith("B"):
        mult = 1e9
        text = text[:-1].strip()
    elif text.endswith("M"):
        mult = 1e6
        text = text[:-1].strip()
    try:
        return float(text) * mult
    except ValueError:
        return None


def format_market_cap(raw: str) -> str:
    """Turn a digit string like '5023629995580' into '$5.02T' when possible."""
    if _is_blank(raw):
        return "—"
    parsed = parse_market_cap(raw)
    if parsed is None:
        digits = raw.replace(",", "").replace("$", "").strip()
        try:
            number = float(digits)
        except ValueError:
            return raw
    else:
        number = parsed
    abs_n = abs(number)
    if abs_n >= 1e12:
        return f"${number / 1e12:.2f}T"
    if abs_n >= 1e9:
        return f"${number / 1e9:.2f}B"
    if abs_n >= 1e6:
        return f"${number / 1e6:.2f}M"
    return f"${number:,.0f}"


def format_market_cap_number(value: Optional[float]) -> str:
    """Compact label for a numeric market cap (heatmap tiles)."""
    if value is None or value <= 0:
        return "—"
    return format_market_cap(str(value))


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


_MONTH_ABBR = {
    "january": "Jan",
    "february": "Feb",
    "march": "Mar",
    "april": "Apr",
    "may": "May",
    "june": "Jun",
    "july": "Jul",
    "august": "Aug",
    "september": "Sep",
    "october": "Oct",
    "november": "Nov",
    "december": "Dec",
}


def _parse_money_number(raw) -> Optional[float]:
    """Parse Nasdaq money / EPS strings like '$2.84 (12/27/2025)' or '$143,756(m)'."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"—", "-", "--", "N/A", "NA"}:
        return None
    match = re.search(r"(-?[\d,]*\.?\d+)", text.replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _parse_eps_ended(raw: str) -> Tuple[Optional[float], Optional[pd.Timestamp], str]:
    """Return (eps_value, ended_date, display_eps) from a revenue EPS cell."""
    text = str(raw or "").strip()
    if not text:
        return None, None, ""
    eps_val = _parse_money_number(text)
    ended = None
    date_match = re.search(r"\((\d{1,2}/\d{1,2}/\d{4})\)", text)
    if date_match:
        ended = pd.to_datetime(date_match.group(1), format="%m/%d/%Y", errors="coerce")
        if pd.isna(ended):
            ended = None
    display = text.split("(")[0].strip() if "(" in text else text
    return eps_val, ended, display


def _month_token(label: str) -> str:
    """Normalize 'September (FYE)' → 'Sep'."""
    base = re.sub(r"\s*\(.*\)\s*", "", str(label or "")).strip()
    key = base.lower()
    if key in _MONTH_ABBR:
        return _MONTH_ABBR[key]
    if len(base) >= 3:
        return base[:3].title()
    return base


def _parse_previous_close(raw: str) -> Optional[float]:
    return _parse_money_number(raw)


def _empty_quarterly_financials() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "FQ",
            "Ended",
            "Revenue",
            "EPS",
            "Consensus",
            "Surprise %",
            "eps_value",
            "ended_ts",
            "month_key",
            "year_key",
        ]
    )


def _parse_revenue_table(payload: dict) -> pd.DataFrame:
    """Flatten Nasdaq revenueTable into one row per reported fiscal quarter."""
    table = ((payload or {}).get("data") or {}).get("revenueTable") or {}
    headers = table.get("headers") or {}
    rows = table.get("rows") or []
    if not headers or not rows:
        return _empty_quarterly_financials()

    fy_cols: List[Tuple[str, int]] = []
    for key in ("value2", "value3", "value4", "value5"):
        label = str(headers.get(key) or "")
        match = re.search(r"(20\d{2})", label)
        if match:
            fy_cols.append((key, int(match.group(1))))
    if not fy_cols:
        return _empty_quarterly_financials()

    records: List[dict] = []
    q_index = 0
    section_month = ""
    pending: Dict[str, Dict[str, str]] = {}

    def flush_section() -> None:
        nonlocal q_index
        if not section_month or section_month.lower().startswith("total"):
            return
        q_index += 1
        month_abbr = _month_token(section_month)
        for col_key, fy_year in fy_cols:
            cell = pending.get(col_key) or {}
            rev_raw = (cell.get("Revenue") or "").strip()
            eps_raw = (cell.get("EPS") or "").strip()
            if not rev_raw and not eps_raw:
                continue
            eps_val, ended, eps_display = _parse_eps_ended(eps_raw)
            year_key = int(ended.year) if ended is not None else fy_year
            records.append(
                {
                    "FQ": f"FY{fy_year} Q{q_index}",
                    "Ended": (
                        ended.strftime("%Y-%m-%d")
                        if ended is not None
                        else f"{month_abbr} {fy_year}"
                    ),
                    "Revenue": rev_raw or "—",
                    "EPS": eps_display or eps_raw or "—",
                    "Consensus": "",
                    "Surprise %": "",
                    "eps_value": eps_val,
                    "ended_ts": ended,
                    "month_key": month_abbr,
                    "year_key": year_key,
                }
            )

    for row in rows:
        label = str(row.get("value1") or "").strip()
        if not label:
            continue
        lower = label.lower()
        if lower in {"revenue", "eps", "dividends"}:
            metric = "EPS" if lower == "eps" else label.title()
            if metric == "Dividends":
                continue
            for col_key, _fy in fy_cols:
                pending.setdefault(col_key, {})
                pending[col_key][metric] = str(row.get(col_key) or "").strip()
            continue

        # New fiscal-quarter section (or Totals)
        flush_section()
        section_month = label
        pending = {}

    flush_section()
    if not records:
        return _empty_quarterly_financials()

    frame = pd.DataFrame(records)
    frame = frame.sort_values(
        by=["ended_ts", "year_key", "FQ"],
        ascending=[False, False, False],
        na_position="last",
    )
    return frame.reset_index(drop=True)


def _surprise_lookup(earnings: pd.DataFrame) -> Dict[Tuple[str, int], Tuple[str, str]]:
    """Map (month_abbr, year) → (consensus, surprise%)."""
    lookup: Dict[Tuple[str, int], Tuple[str, str]] = {}
    if earnings is None or earnings.empty:
        return lookup
    for _, row in earnings.iterrows():
        label = str(row.get("Fiscal Quarter") or "").strip()
        match = re.match(r"([A-Za-z]{3})\s+(\d{4})", label)
        if not match:
            continue
        key = (match.group(1).title(), int(match.group(2)))
        lookup[key] = (
            str(row.get("Consensus") or "").strip(),
            str(row.get("Surprise %") or "").strip(),
        )
    return lookup


def _attach_surprise(financials: pd.DataFrame, earnings: pd.DataFrame) -> pd.DataFrame:
    """Join consensus / surprise onto quarterly financial rows when months align."""
    if financials is None or financials.empty:
        return _empty_quarterly_financials()
    frame = financials.copy()
    lookup = _surprise_lookup(earnings)
    consensus_vals: List[str] = []
    surprise_vals: List[str] = []
    for _, row in frame.iterrows():
        key = (str(row.get("month_key") or ""), int(row.get("year_key") or 0))
        cons, sur = lookup.get(key, ("", ""))
        consensus_vals.append(cons)
        surprise_vals.append(sur)
    frame["Consensus"] = consensus_vals
    frame["Surprise %"] = surprise_vals
    return frame


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_quarterly_financials(ticker: str) -> pd.DataFrame:
    """Fetch ~3Y quarterly revenue/EPS from Nasdaq and keep the last ~8 quarters."""
    ticker = ticker.strip().upper()
    url = NASDAQ_REVENUE_URL.format(ticker=ticker)
    cache_name = f"{ticker}_revenue.json"
    try:
        payload = _nasdaq_get(url)
        try:
            _write_cache(ticker, payload, suffix="_revenue")
        except OSError:
            pass
    except (requests.RequestException, ValueError):
        try:
            payload = _load_named_cache(cache_name)
        except (FileNotFoundError, json.JSONDecodeError):
            return _empty_quarterly_financials()

    frame = _parse_revenue_table(payload)
    if frame.empty:
        return frame
    return frame.head(8).reset_index(drop=True)


def _empty_forecast_period() -> Dict[str, str]:
    return {
        "label": "",
        "consensus": "",
        "high": "",
        "low": "",
        "range": "",
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_earnings_forecast(ticker: str) -> Dict[str, Dict[str, str]]:
    """Next-quarter and current-year analyst consensus + High/Low from Nasdaq."""
    ticker = ticker.strip().upper()
    empty = {"quarter": _empty_forecast_period(), "year": _empty_forecast_period()}
    url = NASDAQ_EARNINGS_FORECAST_URL.format(ticker=ticker)
    cache_name = f"{ticker}_earnings_forecast.json"
    try:
        payload = _nasdaq_get(url)
        try:
            _write_cache(ticker, payload, suffix="_earnings_forecast")
        except OSError:
            pass
    except (requests.RequestException, ValueError):
        try:
            payload = _load_named_cache(cache_name)
        except (FileNotFoundError, json.JSONDecodeError):
            return empty

    data = (payload or {}).get("data") or {}

    def _period(table_key: str) -> Dict[str, str]:
        table = data.get(table_key) or {}
        rows = table.get("rows") or []
        if not rows:
            return _empty_forecast_period()
        row = rows[0] if isinstance(rows[0], dict) else {}
        consensus = row.get("consensusEPSForecast")
        high = row.get("highEPSForecast")
        low = row.get("lowEPSForecast")
        cons_s = "" if consensus is None else str(consensus).strip()
        high_s = "" if high is None else str(high).strip()
        low_s = "" if low is None else str(low).strip()
        range_s = ""
        if high_s and low_s:
            range_s = f"{low_s} – {high_s}"
        elif high_s or low_s:
            range_s = high_s or low_s
        return {
            "label": str(row.get("fiscalEnd") or "").strip(),
            "consensus": cons_s,
            "high": high_s,
            "low": low_s,
            "range": range_s,
        }

    return {"quarter": _period("quarterlyForecast"), "year": _period("yearlyForecast")}


def compute_trailing_per(
    previous_close: str, financials: pd.DataFrame
) -> Optional[float]:
    """Trailing PER = previous close ÷ sum of last 4 quarterly EPS."""
    price = _parse_previous_close(previous_close)
    if price is None or price <= 0 or financials is None or financials.empty:
        return None
    eps_series = financials["eps_value"].dropna() if "eps_value" in financials else []
    if hasattr(eps_series, "head"):
        values = [float(v) for v in eps_series.head(4).tolist() if v is not None]
    else:
        values = []
    if len(values) < 4:
        return None
    ttm = sum(values)
    if ttm == 0:
        return None
    return price / ttm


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


def _day_change_from_frame(frame: pd.DataFrame) -> Optional[float]:
    """Latest close vs prior close as a percent."""
    if frame is None or len(frame) < 2:
        return None
    last = float(frame["close"].iloc[-1])
    prev = float(frame["close"].iloc[-2])
    if prev == 0:
        return None
    return (last - prev) / prev * 100.0


def _day_change_from_local_cache(ticker: str) -> Optional[float]:
    """Instant day-change from existing OHLCV disk cache (no network)."""
    try:
        return _day_change_from_frame(_load_market_cache(ticker))
    except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _summary_fields_from_payload(payload: dict) -> Dict[str, str]:
    """Pull market cap / previous close from a Nasdaq summary payload."""
    out = {"market_cap": "", "previous_close": ""}
    summary = ((payload or {}).get("data") or {}).get("summaryData") or {}
    if not isinstance(summary, dict) or not summary:
        return out
    out["market_cap"] = _labeled_value(summary.get("MarketCap"))
    out["previous_close"] = _labeled_value(summary.get("PreviousClose"))
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_quote_summary(ticker: str) -> Dict[str, str]:
    """
    Lightweight Nasdaq summary only (market cap / previous close).

    Prefers a healthy on-disk cache, then one summary request with assetclass.
    Avoids the heavier company-profile request used by the Company tab.
    """
    symbol = ticker.strip().upper()
    empty = {"market_cap": "", "previous_close": ""}
    if not symbol:
        return empty

    cache_name = f"{symbol}_summary.json"
    try:
        cached = _summary_fields_from_payload(_load_named_cache(cache_name))
        if cached["market_cap"] or cached["previous_close"]:
            return cached
    except (FileNotFoundError, json.JSONDecodeError, TypeError):
        pass

    try:
        payload = _nasdaq_get(
            NASDAQ_SUMMARY_URL.format(ticker=symbol),
            params={"assetclass": "stocks"},
        )
        parsed = _summary_fields_from_payload(payload)
        if parsed["market_cap"] or parsed["previous_close"]:
            try:
                _write_cache(symbol, payload, suffix="_summary")
            except OSError:
                pass
            return parsed
    except (requests.RequestException, ValueError, TypeError):
        pass

    return empty


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_recent_closes(ticker: str) -> Optional[pd.DataFrame]:
    """
    Short recent OHLCV for heatmap day-change only.

    Writes a separate cache file so it never clobbers the full history cache.
    """
    symbol = ticker.strip().upper()
    if not symbol:
        return None

    cache_name = f"{symbol}_heatmap.json"
    today = date.today()
    from_date = today - timedelta(days=40)
    params = {
        "assetclass": "stocks",
        "fromdate": from_date.isoformat(),
        "todate": today.isoformat(),
        "limit": 40,
    }
    try:
        payload = _nasdaq_get(
            NASDAQ_HISTORICAL_URL.format(ticker=symbol), params=params
        )
        frame = _payload_to_dataframe(payload, symbol)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (CACHE_DIR / cache_name).write_text(json.dumps(payload))
        except OSError:
            pass
        return frame
    except (requests.RequestException, ValueError, KeyError, TypeError):
        try:
            payload = _load_named_cache(cache_name)
            return _payload_to_dataframe(payload, symbol)
        except (
            FileNotFoundError,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ):
            return None


def _lit_signals_from_frame(frame: pd.DataFrame) -> List[HeatmapSignal]:
    """Lit signals with tone (empty if indicators cannot run)."""
    try:
        if frame is None or frame.empty or len(frame) < 5:
            return []
        out: List[HeatmapSignal] = []
        for s in compute_signals(add_indicators(frame)):
            if s.get("state") != "on" or not s.get("title"):
                continue
            tone = s.get("tone") if s.get("tone") in ("bull", "bear", "neutral") else "neutral"
            out.append({"title": str(s["title"]), "tone": str(tone)})
        return out
    except Exception:  # noqa: BLE001 — heatmap still works without lamps
        return []


def _lit_signals_from_cache(ticker: str) -> List[HeatmapSignal]:
    """Compute lit signals from local OHLCV cache only (no network)."""
    try:
        return _lit_signals_from_frame(_load_market_cache(ticker))
    except (FileNotFoundError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return []


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_heatmap_metrics(ticker: str) -> dict:
    """
    Market cap, day-change, and lit signals for one heatmap tile.

    Prefer local OHLCV cache for % and signals; summary for market cap.
    """
    symbol = ticker.strip().upper()
    change = _day_change_from_local_cache(symbol)
    signals = _lit_signals_from_cache(symbol)
    summary = fetch_quote_summary(symbol)
    cap = parse_market_cap(summary.get("market_cap", "") or "")

    if change is None:
        recent = fetch_recent_closes(symbol)
        if recent is not None:
            change = _day_change_from_frame(recent)

    return {
        "change_pct": change,
        "market_cap": cap,
        "signals": signals,
    }


def build_heatmap_cells(favorites: Sequence[str]) -> List[HeatmapCell]:
    """
    Build treemap cells: color from day change, area from market cap,
    plus in-cell signal chips (▲ bull / ▼ bear / ◆ caution).
    """
    symbols = [s.strip().upper() for s in favorites if s and s.strip()]
    if not symbols:
        return []

    metrics: Dict[str, dict] = {}
    workers = min(8, max(len(symbols), 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_heatmap_metrics, symbol): symbol for symbol in symbols
        }
        for fut in as_completed(futures):
            symbol = futures[fut]
            try:
                metrics[symbol] = fut.result()
            except Exception:  # noqa: BLE001 — keep other tiles rendering
                metrics[symbol] = {
                    "change_pct": None,
                    "market_cap": None,
                    "signals": [],
                }

    caps = [metrics[s].get("market_cap") for s in symbols]
    changes = [metrics[s].get("change_pct") for s in symbols]
    signal_lists: List[List[HeatmapSignal]] = []
    for s in symbols:
        raw = metrics[s].get("signals") or []
        cleaned: List[HeatmapSignal] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            tone = item.get("tone") if item.get("tone") in ("bull", "bear", "neutral") else "neutral"
            cleaned.append({"title": title, "tone": str(tone)})
        signal_lists.append(cleaned)

    positive = [c for c in caps if c is not None and c > 0]
    total = float(sum(positive)) if positive else float(len(symbols))
    floor = total * HEATMAP_SIZE_FLOOR_FRAC
    if positive:
        floor = max(floor, min(positive) * 0.15)
    # Keep floors from swallowing the whole map when many names lack caps
    floor = min(floor, total / max(len(symbols) * 1.5, 1.0))
    floor = max(floor, 1.0)

    cells: List[HeatmapCell] = []
    for symbol, cap, change, sigs in zip(symbols, caps, changes, signal_lists):
        if cap is not None and cap > 0:
            size = max(float(cap), floor)
        else:
            size = floor
        cells.append(
            {
                "ticker": symbol,
                "change_pct": change,
                "market_cap": cap,
                "size": size,
                "cap_label": format_market_cap_number(cap),
                "signals": sigs,
            }
        )
    return cells


@st.cache_data(ttl=300, show_spinner=False)
def build_heatmap_cells_cached(favorites: Tuple[str, ...]) -> List[HeatmapCell]:
    """Cached wrapper so repeat Heatmap toggles skip the network burst."""
    return build_heatmap_cells(favorites)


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


def reorder_favorites(order: Sequence[str]) -> List[str]:
    """Persist favorites in the given order (unknown symbols ignored)."""
    current = load_ticker_favorites()
    current_set = set(current)
    cleaned: List[str] = []
    for item in order:
        if not isinstance(item, str):
            continue
        symbol = item.strip().upper()
        if symbol in current_set and symbol not in cleaned:
            cleaned.append(symbol)
    for symbol in current:
        if symbol not in cleaned:
            cleaned.append(symbol)
    cleaned = cleaned[:TICKER_FAVORITES_LIMIT]
    _save_ticker_favorites(cleaned)
    return cleaned


def _set_active_ticker(symbol: str) -> None:
    """
    Commit the ticker used for fetches / hero.

    Does not write ticker_input — that key belongs to the selectbox widget.
    main() syncs ticker_input from active_ticker before the selectbox renders;
    on_change may uppercase ticker_input directly (allowed in callbacks).
    """
    cleaned = (symbol or "").strip().upper()
    if not cleaned:
        return
    st.session_state["active_ticker"] = cleaned
    _ensure_ticker_option(cleaned)


def _normalize_ticker_input() -> None:
    """Uppercase listbox changes and pin them as the active ticker."""
    value = st.session_state.get("ticker_input")
    if isinstance(value, str) and value.strip():
        cleaned = value.strip().upper()
        st.session_state["ticker_input"] = cleaned
        _set_active_ticker(cleaned)


def _ensure_ticker_option(symbol: str) -> None:
    """Append a symbol to the stable options list (never reorder existing)."""
    cleaned = (symbol or "").strip().upper()
    if not cleaned:
        return
    opts: List[str] = st.session_state.setdefault("ticker_options", [])
    if cleaned not in opts:
        opts.append(cleaned)


def build_ticker_options(history: List[str]) -> List[str]:
    """
    Stable listbox choices: membership can grow, but existing order does not
    reshuffle. Forcing DEFAULT first used to make interval toggles snap back
    to SPCX when Streamlit re-bound the selectbox.
    """
    opts: List[str] = st.session_state.setdefault("ticker_options", [])
    for symbol in [*history, DEFAULT_TICKER]:
        _ensure_ticker_option(symbol)

    active = st.session_state.get("active_ticker")
    if isinstance(active, str) and active.strip():
        _ensure_ticker_option(active)

    # Keep active if we have to trim
    if len(opts) > TICKER_HISTORY_LIMIT:
        active_sym = (
            active.strip().upper()
            if isinstance(active, str) and active.strip()
            else ""
        )
        kept = opts[:TICKER_HISTORY_LIMIT]
        if active_sym and active_sym not in kept:
            kept = [active_sym, *[s for s in kept if s != active_sym]][
                :TICKER_HISTORY_LIMIT
            ]
        st.session_state["ticker_options"] = kept
        opts = kept
    return list(opts)


def _query_param_symbol(name: str) -> str:
    raw = st.query_params.get(name)
    if not raw:
        return ""
    return (raw if isinstance(raw, str) else str(raw)).strip().upper()


def _clear_query_param(name: str) -> None:
    try:
        del st.query_params[name]
    except KeyError:
        pass


def apply_forget_request() -> None:
    """Honor ?forget=TICKER from the selectbox ✕ control."""
    symbol = _query_param_symbol("forget")
    if not symbol:
        return
    _clear_query_param("forget")
    remaining = forget_ticker(symbol)
    opts: List[str] = st.session_state.get("ticker_options", [])
    if isinstance(opts, list) and symbol in opts:
        st.session_state["ticker_options"] = [s for s in opts if s != symbol]
    current = st.session_state.get("active_ticker") or st.session_state.get(
        "ticker_input"
    )
    if isinstance(current, str) and current.strip().upper() == symbol:
        _set_active_ticker(remaining[0] if remaining else DEFAULT_TICKER)
    st.rerun()


def apply_favorites_order_request() -> None:
    """Honor ?fav_order=AAPL,MSFT,… from sidebar drag-and-drop."""
    raw = st.query_params.get("fav_order")
    if not raw:
        return
    _clear_query_param("fav_order")
    text = raw if isinstance(raw, str) else str(raw)
    order = [part.strip().upper() for part in text.split(",") if part.strip()]
    if order:
        reorder_favorites(order)
    st.rerun()


def _pick_favorite(symbol: str) -> None:
    """Sidebar pick: swap the main chart ticker in-place (no new tab)."""
    _set_active_ticker(symbol)
    st.session_state["view_mode"] = VIEW_MODE_CHART


def _remove_favorite_click(symbol: str) -> None:
    """Sidebar ✕: drop a favorite without navigating away."""
    remove_favorite(symbol)


def _toggle_heatmap_view() -> None:
    """Flip main pane between chart and favorites heatmap."""
    current = st.session_state.get("view_mode", VIEW_MODE_CHART)
    st.session_state["view_mode"] = (
        VIEW_MODE_CHART if current == VIEW_MODE_HEATMAP else VIEW_MODE_HEATMAP
    )


def _open_ticker_from_heatmap(symbol: str) -> None:
    """Heatmap cell / button: open that ticker on the chart view."""
    _set_active_ticker(symbol)
    st.session_state["view_mode"] = VIEW_MODE_CHART


def render_favorites_sidebar() -> None:
    """Left menu: Heatmap toggle, click loads main chart; hover-✕ removes."""
    favorites = load_ticker_favorites()
    current = st.session_state.get("active_ticker") or st.session_state.get(
        "ticker_input"
    )
    current_symbol = (
        current.strip().upper() if isinstance(current, str) else DEFAULT_TICKER
    )
    already = current_symbol in favorites
    heat_on = st.session_state.get("view_mode") == VIEW_MODE_HEATMAP

    with st.sidebar:
        # Always secondary — primary fill turns white and hides the label.
        st.button(
            "Heatmap · On" if heat_on else "Heatmap",
            key="view_heatmap",
            use_container_width=True,
            type="secondary",
            on_click=_toggle_heatmap_view,
            help="Show favorites day-change heatmap sized by market cap",
        )

        if not favorites:
            st.markdown(
                '<div class="sx-side-empty">No favorites yet</div>',
                unsafe_allow_html=True,
            )
        else:
            for symbol in favorites:
                active_cls = " is-active" if symbol == current_symbol else ""
                icon_url = resolve_ticker_icon(symbol)
                if icon_url:
                    icon_html = (
                        f'<img class="sx-fav-icon" src="{html.escape(icon_url, quote=True)}" '
                        'alt="" width="20" height="20" onerror="this.remove()" />'
                    )
                else:
                    icon_html = '<span class="sx-fav-icon sx-fav-icon-empty"></span>'
                # One visual row: grip + icon are decorative; buttons drive pick/remove.
                safe_symbol = html.escape(symbol, quote=True)
                st.markdown(
                    (
                        f'<div class="sx-fav-head{active_cls}" data-symbol="{safe_symbol}">'
                        f'<span class="sx-fav-grip" title="Drag to reorder" '
                        f'data-symbol="{safe_symbol}">⠿</span>'
                        f"{icon_html}</div>"
                    ),
                    unsafe_allow_html=True,
                )
                col_pick, col_x = st.columns([5.2, 1.0], gap="small")
                with col_pick:
                    st.button(
                        symbol,
                        key=f"fav_pick_{symbol}",
                        use_container_width=True,
                        type="tertiary",
                        on_click=_pick_favorite,
                        args=(symbol,),
                    )
                with col_x:
                    st.button(
                        "✕",
                        key=f"fav_unfav_{symbol}",
                        use_container_width=True,
                        type="tertiary",
                        on_click=_remove_favorite_click,
                        args=(symbol,),
                    )

        inject_favorites_row_hover()
        inject_favorites_drag_reorder()

        if current_symbol and not already:
            if st.button(
                f"Add  {current_symbol}",
                key="fav_add_current",
                use_container_width=True,
                type="secondary",
                help=f"Save chart ticker {current_symbol} to favorites",
            ):
                add_favorite(current_symbol)
                st.rerun()


def inject_favorites_row_hover() -> None:
    """Show favorite ✕ only while the row is hovered (parent-page JS)."""
    parent_js = """
(function () {
  const doc = document;
  function setXVisible(wrap, on) {
    wrap.querySelectorAll('[data-testid="stColumn"]:last-child button').forEach((btn) => {
      btn.style.setProperty('visibility', on ? 'visible' : 'hidden', 'important');
      btn.style.setProperty('pointer-events', on ? 'auto' : 'none', 'important');
      btn.style.setProperty('color', on ? '#5A5A5A' : 'transparent', 'important');
      btn.querySelectorAll('p').forEach((p) => {
        p.style.setProperty('color', on ? '#5A5A5A' : 'transparent', 'important');
      });
    });
  }
  function wire() {
    const side = doc.querySelector('section[data-testid="stSidebar"]');
    if (!side) return;
    side.querySelectorAll('[data-testid="stElementContainer"]').forEach((box) => {
      if (!box.querySelector('.sx-fav-head')) return;
      const wrap = box.nextElementSibling;
      if (!wrap || wrap.getAttribute('data-testid') !== 'stLayoutWrapper') return;
      if (wrap.dataset.sxFavHover === '1') return;
      wrap.dataset.sxFavHover = '1';
      setXVisible(wrap, false);
      wrap.addEventListener('mouseenter', () => setXVisible(wrap, true));
      wrap.addEventListener('mouseleave', () => setXVisible(wrap, false));
    });
  }
  wire();
  if (!window.__sxFavHoverObs) {
    window.__sxFavHoverObs = new MutationObserver(() => wire());
    window.__sxFavHoverObs.observe(doc.body, { childList: true, subtree: true });
  }
})();
"""
    components.html(
        f"""
<script>
(() => {{
  const script = document.createElement("script");
  script.textContent = {json.dumps(parent_js)};
  window.parent.document.head.appendChild(script);
}})();
</script>
""",
        height=0,
        width=0,
    )


def inject_favorites_drag_reorder() -> None:
    """Pointer drag-reorder for favorites; persists via ?fav_order=."""
    parent_js = """
(function () {
  const doc = document;
  const win = window;
  if (win.__sxFavDragInstalled) {
    win.__sxFavDragWire && win.__sxFavDragWire();
    return;
  }
  win.__sxFavDragInstalled = true;

  let sideEl = null;
  let dragUnit = null;
  let didDrag = false;
  let startX = 0;
  let startY = 0;
  let armed = false;
  let suppressClick = false;

  function units(side) {
    const out = [];
    side.querySelectorAll('.sx-fav-head[data-symbol]').forEach((head) => {
      const headBox = head.closest('[data-testid="stElementContainer"]');
      if (!headBox) return;
      const wrap = headBox.nextElementSibling;
      if (!wrap || wrap.getAttribute('data-testid') !== 'stLayoutWrapper') return;
      out.push({
        symbol: (head.getAttribute('data-symbol') || '').toUpperCase(),
        head: head,
        headBox: headBox,
        wrap: wrap,
      });
    });
    return out;
  }

  function clearMarks(side) {
    side.querySelectorAll('.sx-fav-drop-before, .sx-fav-unit-dragging').forEach((el) => {
      el.classList.remove('sx-fav-drop-before', 'sx-fav-unit-dragging');
    });
  }

  function moveUnitBefore(unit, beforeUnit) {
    if (!unit || !beforeUnit || unit.headBox === beforeUnit.headBox) return;
    const parent = beforeUnit.headBox.parentNode;
    if (!parent) return;
    parent.insertBefore(unit.headBox, beforeUnit.headBox);
    parent.insertBefore(unit.wrap, unit.headBox.nextSibling);
  }

  function moveUnitAfter(unit, afterUnit) {
    if (!unit || !afterUnit || unit.headBox === afterUnit.headBox) return;
    const parent = afterUnit.wrap.parentNode;
    if (!parent) return;
    const ref = afterUnit.wrap.nextSibling;
    parent.insertBefore(unit.headBox, ref);
    parent.insertBefore(unit.wrap, unit.headBox.nextSibling);
  }

  function unitFromPoint(x, y, side) {
    const hit = doc.elementFromPoint(x, y);
    if (!hit || !side.contains(hit)) return null;
    const head = hit.closest('.sx-fav-head[data-symbol]');
    if (head) {
      return units(side).find((u) => u.head === head) || null;
    }
    const wrap = hit.closest('[data-testid="stLayoutWrapper"]');
    if (!wrap) return null;
    return units(side).find((u) => u.wrap === wrap) || null;
  }

  function commitOrder(side) {
    const order = units(side).map((u) => u.symbol).filter(Boolean);
    if (!order.length) return;
    const url = new URL(win.location.href);
    url.searchParams.set('fav_order', order.join(','));
    win.location.assign(url.toString());
  }

  function armDrag(unit, event) {
    if (event.button !== 0) return;
    armed = true;
    didDrag = false;
    suppressClick = false;
    dragUnit = unit;
    startX = event.clientX;
    startY = event.clientY;
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch (err) {}
  }

  function onPointerMove(event) {
    if (!armed || !dragUnit || !sideEl) return;
    const dx = event.clientX - startX;
    const dy = event.clientY - startY;
    if (!didDrag && Math.abs(dx) + Math.abs(dy) < 7) return;
    if (!didDrag) {
      didDrag = true;
      suppressClick = true;
      dragUnit.headBox.classList.add('sx-fav-unit-dragging');
      dragUnit.wrap.classList.add('sx-fav-unit-dragging');
    }
    event.preventDefault();
    const over = unitFromPoint(event.clientX, event.clientY, sideEl);
    if (!over || over.symbol === dragUnit.symbol) return;
    clearMarks(sideEl);
    dragUnit.headBox.classList.add('sx-fav-unit-dragging');
    dragUnit.wrap.classList.add('sx-fav-unit-dragging');
    const rect = over.wrap.getBoundingClientRect();
    if (event.clientY < rect.top + rect.height / 2) {
      over.headBox.classList.add('sx-fav-drop-before');
      moveUnitBefore(dragUnit, over);
    } else {
      over.wrap.classList.add('sx-fav-drop-before');
      moveUnitAfter(dragUnit, over);
    }
  }

  function onPointerUp() {
    if (!armed) return;
    armed = false;
    const side = sideEl;
    const moved = didDrag;
    if (dragUnit) {
      dragUnit.headBox.classList.remove('sx-fav-unit-dragging');
      dragUnit.wrap.classList.remove('sx-fav-unit-dragging');
    }
    if (side) clearMarks(side);
    dragUnit = null;
    didDrag = false;
    if (moved && side) commitOrder(side);
  }

  function wireUnit(unit, side) {
    if (unit.wrap.dataset.sxFavDrag === '1') return;
    unit.wrap.dataset.sxFavDrag = '1';

    const grip = unit.head.querySelector('.sx-fav-grip');
    const pickBtn = unit.wrap.querySelector(
      '[data-testid="stColumn"]:first-child button'
    );

    if (grip) {
      grip.addEventListener('pointerdown', (event) => {
        event.preventDefault();
        armDrag(unit, event);
      });
    }
    if (pickBtn) {
      pickBtn.addEventListener('pointerdown', (event) => armDrag(unit, event));
      pickBtn.addEventListener('click', (event) => {
        if (!suppressClick) return;
        event.preventDefault();
        event.stopPropagation();
        suppressClick = false;
      }, true);
    }
  }

  function wire() {
    sideEl = doc.querySelector('section[data-testid="stSidebar"]');
    if (!sideEl) return;
    units(sideEl).forEach((unit) => wireUnit(unit, sideEl));
  }

  win.__sxFavDragWire = wire;
  doc.addEventListener('pointermove', onPointerMove, true);
  doc.addEventListener('pointerup', onPointerUp, true);
  doc.addEventListener('pointercancel', onPointerUp, true);
  wire();
  if (!win.__sxFavDragObs) {
    win.__sxFavDragObs = new MutationObserver(() => wire());
    win.__sxFavDragObs.observe(doc.body, { childList: true, subtree: true });
  }
})();
"""
    components.html(
        f"""
<script>
(() => {{
  const script = document.createElement("script");
  script.textContent = {json.dumps(parent_js)};
  window.parent.document.head.appendChild(script);
}})();
</script>
""",
        height=0,
        width=0,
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
    """Keep the fetched ~2Y window for Day / Week / Month charts."""
    if df.empty:
        return df
    end = df["date"].max()
    start = end - pd.Timedelta(days=365 * HISTORY_YEARS)
    return df.loc[df["date"] >= start].reset_index(drop=True)


class Signal(TypedDict):
    id: str
    title: str
    state: str  # "on" | "off"
    tone: str  # "bull" | "bear" | "neutral"
    detail: str


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach MA5/MA25/MA75, Bollinger, RSI(14), MACD(12/26/9), 52-week extremes,
    and MA25 deviation % on the bar series.

    ma25_dev = (close - ma25) / ma25 * 100
    bb_width = (bb_upper - bb_lower) / bb_mid
    """
    out = df.copy()
    close = out["close"]
    out["ma5"] = close.rolling(window=MA_FAST_WINDOW, min_periods=MA_FAST_WINDOW).mean()
    out["ma25"] = close.rolling(window=MA_WINDOW, min_periods=MA_WINDOW).mean()
    out["ma75"] = close.rolling(window=MA_SLOW_WINDOW, min_periods=MA_SLOW_WINDOW).mean()
    rolling = close.rolling(window=BB_WINDOW, min_periods=BB_WINDOW)
    mid = rolling.mean()
    std = rolling.std(ddof=0)
    out["bb_mid"] = mid
    out["bb_upper"] = mid + BB_STD * std
    out["bb_lower"] = mid - BB_STD * std
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]
    out["ma25_dev"] = ((close - out["ma25"]) / out["ma25"]) * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / RSI_WINDOW, min_periods=RSI_WINDOW, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_WINDOW, min_periods=RSI_WINDOW, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # No losses → 100; no gains → 0 (avoids all-NaN on one-way stretches)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_gain == 0) & (avg_loss > 0), 0.0)
    out["rsi14"] = rsi

    ema_fast = close.ewm(span=MACD_FAST, adjust=False, min_periods=MACD_FAST).mean()
    ema_slow = close.ewm(span=MACD_SLOW, adjust=False, min_periods=MACD_SLOW).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=MACD_SIGNAL, adjust=False, min_periods=MACD_SIGNAL).mean()
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd - macd_signal

    out["high_52w"] = out["high"].rolling(window=WEEK52_WINDOW, min_periods=min(60, WEEK52_WINDOW)).max()
    out["low_52w"] = out["low"].rolling(window=WEEK52_WINDOW, min_periods=min(60, WEEK52_WINDOW)).min()

    out["direction"] = close >= out["open"]
    # Tiny body so doji candles still render
    body_top = out[["open", "close"]].max(axis=1)
    body_bot = out[["open", "close"]].min(axis=1)
    flat = (body_top - body_bot).abs() < 1e-9
    out["body_high"] = body_top.where(~flat, body_top + 1e-4)
    out["body_low"] = body_bot
    return out


def _swing_indices(series: pd.Series, order: int, kind: str) -> List[int]:
    """Local extrema indices; kind is 'low' or 'high'."""
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    if n < order * 2 + 1:
        return []
    found: List[int] = []
    for i in range(order, n - order):
        window = vals[i - order : i + order + 1]
        if kind == "low" and vals[i] == np.nanmin(window) and np.isfinite(vals[i]):
            found.append(i)
        elif kind == "high" and vals[i] == np.nanmax(window) and np.isfinite(vals[i]):
            found.append(i)
    return found


def _pattern_signals(df: pd.DataFrame) -> List[Signal]:
    """
    Conservative named-pattern heuristics. At most one highest-score pattern is kept
    by the caller; this returns candidates with score encoded in detail prefix.
    """
    if len(df) < 40:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    dates = df["date"]
    candidates: List[tuple[float, Signal]] = []

    lows_idx = _swing_indices(low, SWING_ORDER, "low")
    highs_idx = _swing_indices(high, SWING_ORDER, "high")

    # Double bottom: two similar swing lows, second recent, price reclaiming mid
    if len(lows_idx) >= 2:
        i1, i2 = lows_idx[-2], lows_idx[-1]
        p1, p2 = float(low.iloc[i1]), float(low.iloc[i2])
        sep = i2 - i1
        near = len(df) - 1 - i2 <= 30
        if sep >= 10 and near and p1 > 0 and abs(p2 - p1) / p1 <= 0.03:
            mid = (p1 + p2) / 2.0
            neck = float(high.iloc[i1:i2 + 1].max()) if i2 > i1 else mid
            reclaim = float(close.iloc[-1]) >= mid
            approach = float(close.iloc[-1]) >= neck * 0.98
            if reclaim or approach:
                score = 0.85 if approach else 0.7
                d1 = pd.Timestamp(dates.iloc[i1]).strftime("%Y-%m-%d")
                d2 = pd.Timestamp(dates.iloc[i2]).strftime("%Y-%m-%d")
                candidates.append(
                    (
                        score,
                        Signal(
                            id="double_bottom",
                            title="2BOT",
                            state="on",
                            tone="bull",
                            detail=f"Possible double bottom near {p2:.2f} ({d1} / {d2})",
                        ),
                    )
                )

    # Double top: two similar swing highs, second recent, failing under mid
    if len(highs_idx) >= 2:
        i1, i2 = highs_idx[-2], highs_idx[-1]
        p1, p2 = float(high.iloc[i1]), float(high.iloc[i2])
        sep = i2 - i1
        near = len(df) - 1 - i2 <= 30
        if sep >= 10 and near and p1 > 0 and abs(p2 - p1) / p1 <= 0.03:
            mid = (p1 + p2) / 2.0
            failing = float(close.iloc[-1]) <= mid
            if failing:
                score = 0.8
                d1 = pd.Timestamp(dates.iloc[i1]).strftime("%Y-%m-%d")
                d2 = pd.Timestamp(dates.iloc[i2]).strftime("%Y-%m-%d")
                candidates.append(
                    (
                        score,
                        Signal(
                            id="double_top",
                            title="2TOP",
                            state="on",
                            tone="bear",
                            detail=f"Possible double top near {p2:.2f} ({d1} / {d2})",
                        ),
                    )
                )

    # Ascending / descending triangle on last ~40 bars (pivot geometry)
    window = df.tail(40)
    w_highs = _swing_indices(window["high"].reset_index(drop=True), 3, "high")
    w_lows = _swing_indices(window["low"].reset_index(drop=True), 3, "low")
    if len(w_highs) >= 2 and len(w_lows) >= 2:
        hi_vals = [float(window["high"].iloc[i]) for i in w_highs[-3:]]
        lo_vals = [float(window["low"].iloc[i]) for i in w_lows[-3:]]
        hi_flat = (max(hi_vals) - min(hi_vals)) / max(hi_vals) <= 0.015 if hi_vals else False
        lo_rising = lo_vals[-1] > lo_vals[0] * 1.01
        lo_flat = (max(lo_vals) - min(lo_vals)) / max(lo_vals) <= 0.015 if lo_vals else False
        hi_falling = hi_vals[-1] < hi_vals[0] * 0.99
        if hi_flat and lo_rising:
            candidates.append(
                (
                    0.65,
                    Signal(
                        id="asc_triangle",
                        title="ASC△",
                        state="on",
                        tone="bull",
                        detail="Possible ascending triangle — flat highs, rising lows",
                    ),
                )
            )
        if lo_flat and hi_falling:
            candidates.append(
                (
                    0.65,
                    Signal(
                        id="desc_triangle",
                        title="DESC△",
                        state="on",
                        tone="bear",
                        detail="Possible descending triangle — flat lows, falling highs",
                    ),
                )
            )

    if not candidates:
        return []
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [candidates[0][1]]


def compute_signals(df: pd.DataFrame) -> List[Signal]:
    """
    Answer-first signal lamps from indicator series (typically daily).

    Synthetic check (golden cross): after a run of ma25 < ma75 then a flip,
    `golden_cross` should light within CROSS_LOOKBACK bars.
    """
    empty: List[Signal] = [
        Signal(id="golden_cross", title="GOLD X", state="off", tone="bull", detail=""),
        Signal(id="death_cross", title="DEATH X", state="off", tone="bear", detail=""),
        Signal(id="bb_squeeze", title="BB SQZ", state="off", tone="neutral", detail=""),
        Signal(id="bb_break", title="BB BRK", state="off", tone="neutral", detail=""),
        Signal(id="rsi", title="RSI", state="off", tone="neutral", detail=""),
        Signal(id="vol_spike", title="VOL", state="off", tone="neutral", detail=""),
    ]
    if df is None or df.empty or len(df) < 5:
        return empty

    signals: List[Signal] = []
    last = df.iloc[-1]
    look = min(CROSS_LOOKBACK, len(df))

    # --- Trend / cross ---
    golden_on = False
    death_on = False
    if "ma25" in df.columns and "ma75" in df.columns:
        ma25 = df["ma25"]
        ma75 = df["ma75"]
        diff = ma25 - ma75
        valid = diff.dropna()
        if len(valid) >= 2:
            crossed_up = (diff.shift(1) <= 0) & (diff > 0)
            crossed_down = (diff.shift(1) >= 0) & (diff < 0)
            cur = float(diff.iloc[-1]) if pd.notna(diff.iloc[-1]) else 0.0
            golden_on = bool(cur > 0 and crossed_up.iloc[-look:].any())
            death_on = bool(cur < 0 and crossed_down.iloc[-look:].any())

    signals.append(
        Signal(
            id="golden_cross",
            title="GOLD X",
            state="on" if golden_on else "off",
            tone="bull",
            detail="MA25 crossed above MA75" if golden_on else "",
        )
    )
    signals.append(
        Signal(
            id="death_cross",
            title="DEATH X",
            state="on" if death_on else "off",
            tone="bear",
            detail="MA25 crossed below MA75" if death_on else "",
        )
    )

    # --- BB squeeze / break ---
    squeeze_on = False
    break_on = False
    break_tone = "neutral"
    break_title = "BB BRK"
    break_detail = ""
    if "bb_width" in df.columns and pd.notna(last.get("bb_width")):
        widths = df["bb_width"].dropna()
        if len(widths) >= 10:
            recent = widths.iloc[-min(BB_SQUEEZE_LOOKBACK, len(widths)) :]
            threshold = float(recent.quantile(0.20))
            squeeze_on = float(last["bb_width"]) <= threshold
    if all(k in df.columns for k in ("bb_upper", "bb_lower")):
        c = float(last["close"])
        up = last.get("bb_upper")
        lo = last.get("bb_lower")
        if pd.notna(up) and c > float(up):
            break_on = True
            break_tone = "bull"
            break_title = "BB↑"
            break_detail = "Close above upper Bollinger Band"
        elif pd.notna(lo) and c < float(lo):
            break_on = True
            break_tone = "bear"
            break_title = "BB↓"
            break_detail = "Close below lower Bollinger Band"

    signals.append(
        Signal(
            id="bb_squeeze",
            title="BB SQZ",
            state="on" if squeeze_on else "off",
            tone="neutral",
            detail="Bandwidth in lowest 20% of lookback" if squeeze_on else "",
        )
    )
    signals.append(
        Signal(
            id="bb_break",
            title=break_title,
            state="on" if break_on else "off",
            tone=break_tone,
            detail=break_detail,
        )
    )

    # --- RSI ---
    rsi_on = False
    rsi_tone = "neutral"
    rsi_title = "RSI"
    rsi_detail = ""
    rsi_val = last.get("rsi14") if "rsi14" in df.columns else None
    if pd.notna(rsi_val):
        rv = float(rsi_val)
        if rv >= 70:
            rsi_on = True
            rsi_tone = "bear"
            rsi_title = "RSI↑"
            rsi_detail = f"RSI(14) {rv:.0f}"
        elif rv <= 30:
            rsi_on = True
            rsi_tone = "bull"
            rsi_title = "RSI↓"
            rsi_detail = f"RSI(14) {rv:.0f}"
    signals.append(
        Signal(
            id="rsi",
            title=rsi_title,
            state="on" if rsi_on else "off",
            tone=rsi_tone,
            detail=rsi_detail,
        )
    )

    # --- Volume spike ---
    vol_on = False
    if "volume" in df.columns and len(df) > VOLUME_MEDIAN_WINDOW:
        prior = df["volume"].iloc[-(VOLUME_MEDIAN_WINDOW + 1) : -1]
        med = float(prior.median()) if len(prior) else 0.0
        last_vol = float(last["volume"]) if pd.notna(last["volume"]) else 0.0
        vol_on = med > 0 and last_vol >= 2.0 * med
    signals.append(
        Signal(
            id="vol_spike",
            title="VOL",
            state="on" if vol_on else "off",
            tone="neutral",
            detail="Latest volume ≥ 2× median of prior 20 bars" if vol_on else "",
        )
    )

    # --- MACD cross (recent) ---
    macd_cross_on = False
    macd_cross_tone = "neutral"
    macd_cross_title = "MACD X"
    macd_cross_detail = ""
    if "macd" in df.columns and "macd_signal" in df.columns:
        mdiff = df["macd"] - df["macd_signal"]
        if mdiff.dropna().shape[0] >= 2:
            m_look = min(MACD_CROSS_LOOKBACK, len(mdiff))
            crossed_up = (mdiff.shift(1) <= 0) & (mdiff > 0)
            crossed_down = (mdiff.shift(1) >= 0) & (mdiff < 0)
            cur_m = float(mdiff.iloc[-1]) if pd.notna(mdiff.iloc[-1]) else 0.0
            if cur_m > 0 and bool(crossed_up.iloc[-m_look:].any()):
                macd_cross_on = True
                macd_cross_tone = "bull"
                macd_cross_title = "MACD↑"
                macd_cross_detail = "MACD crossed above signal line"
            elif cur_m < 0 and bool(crossed_down.iloc[-m_look:].any()):
                macd_cross_on = True
                macd_cross_tone = "bear"
                macd_cross_title = "MACD↓"
                macd_cross_detail = "MACD crossed below signal line"
    signals.append(
        Signal(
            id="macd_cross",
            title=macd_cross_title,
            state="on" if macd_cross_on else "off",
            tone=macd_cross_tone,
            detail=macd_cross_detail,
        )
    )

    # --- MACD histogram flip ---
    hist_on = False
    hist_tone = "neutral"
    hist_title = "HIST"
    hist_detail = ""
    if "macd_hist" in df.columns and len(df) >= 2:
        h0 = df["macd_hist"].iloc[-1]
        h1 = df["macd_hist"].iloc[-2]
        if pd.notna(h0) and pd.notna(h1):
            if float(h1) <= 0 < float(h0):
                hist_on = True
                hist_tone = "bull"
                hist_title = "HIST↑"
                hist_detail = "MACD histogram flipped positive"
            elif float(h1) >= 0 > float(h0):
                hist_on = True
                hist_tone = "bear"
                hist_title = "HIST↓"
                hist_detail = "MACD histogram flipped negative"
    signals.append(
        Signal(
            id="macd_hist",
            title=hist_title,
            state="on" if hist_on else "off",
            tone=hist_tone,
            detail=hist_detail,
        )
    )

    # --- Price × MA25 cross ---
    px_on = False
    px_tone = "neutral"
    px_title = "PX·MA"
    px_detail = ""
    if "ma25" in df.columns:
        px_diff = df["close"] - df["ma25"]
        if px_diff.dropna().shape[0] >= 2:
            p_look = min(PRICE_MA_LOOKBACK, len(px_diff))
            crossed_up = (px_diff.shift(1) <= 0) & (px_diff > 0)
            crossed_down = (px_diff.shift(1) >= 0) & (px_diff < 0)
            cur_p = float(px_diff.iloc[-1]) if pd.notna(px_diff.iloc[-1]) else 0.0
            if cur_p > 0 and bool(crossed_up.iloc[-p_look:].any()):
                px_on = True
                px_tone = "bull"
                px_title = "PX>MA"
                px_detail = "Close crossed above MA25"
            elif cur_p < 0 and bool(crossed_down.iloc[-p_look:].any()):
                px_on = True
                px_tone = "bear"
                px_title = "PX<MA"
                px_detail = "Close crossed below MA25"
    signals.append(
        Signal(
            id="price_ma",
            title=px_title,
            state="on" if px_on else "off",
            tone=px_tone,
            detail=px_detail,
        )
    )

    # --- Gap ---
    gap_on = False
    gap_tone = "neutral"
    gap_title = "GAP"
    gap_detail = ""
    if len(df) >= 2:
        prev_close = float(df["close"].iloc[-2])
        open_v = float(last["open"])
        if prev_close > 0:
            gap_pct = (open_v - prev_close) / prev_close
            if gap_pct >= GAP_MIN_PCT:
                gap_on = True
                gap_tone = "bull"
                gap_title = "GAP↑"
                gap_detail = f"Open gapped +{gap_pct * 100:.1f}% vs prior close"
            elif gap_pct <= -GAP_MIN_PCT:
                gap_on = True
                gap_tone = "bear"
                gap_title = "GAP↓"
                gap_detail = f"Open gapped {gap_pct * 100:.1f}% vs prior close"
    signals.append(
        Signal(
            id="gap",
            title=gap_title,
            state="on" if gap_on else "off",
            tone=gap_tone,
            detail=gap_detail,
        )
    )

    # --- 52-week high / low ---
    w52_on = False
    w52_tone = "neutral"
    w52_title = "52W"
    w52_detail = ""
    if "high_52w" in df.columns and "low_52w" in df.columns:
        c = float(last["close"])
        hi = last.get("high_52w")
        lo = last.get("low_52w")
        if pd.notna(hi) and float(hi) > 0 and c >= float(hi) * 0.99:
            w52_on = True
            w52_tone = "bull"
            w52_title = "52W↑"
            w52_detail = f"Close near 52-week high ({float(hi):.2f})"
        elif pd.notna(lo) and float(lo) > 0 and c <= float(lo) * 1.01:
            w52_on = True
            w52_tone = "bear"
            w52_title = "52W↓"
            w52_detail = f"Close near 52-week low ({float(lo):.2f})"
    signals.append(
        Signal(
            id="week52",
            title=w52_title,
            state="on" if w52_on else "off",
            tone=w52_tone,
            detail=w52_detail,
        )
    )

    # --- Engulfing ---
    eng_on = False
    eng_tone = "neutral"
    eng_title = "ENGULF"
    eng_detail = ""
    if len(df) >= 2:
        prev = df.iloc[-2]
        o0, c0 = float(last["open"]), float(last["close"])
        o1, c1 = float(prev["open"]), float(prev["close"])
        prev_bull = c1 >= o1
        curr_bull = c0 >= o0
        body0_hi, body0_lo = max(o0, c0), min(o0, c0)
        body1_hi, body1_lo = max(o1, c1), min(o1, c1)
        if (not prev_bull) and curr_bull and body0_lo <= body1_lo and body0_hi >= body1_hi:
            eng_on = True
            eng_tone = "bull"
            eng_title = "ENG↑"
            eng_detail = "Bullish engulfing candle"
        elif prev_bull and (not curr_bull) and body0_lo <= body1_lo and body0_hi >= body1_hi:
            eng_on = True
            eng_tone = "bear"
            eng_title = "ENG↓"
            eng_detail = "Bearish engulfing candle"
    signals.append(
        Signal(
            id="engulfing",
            title=eng_title,
            state="on" if eng_on else "off",
            tone=eng_tone,
            detail=eng_detail,
        )
    )

    # --- Hammer / shooting star (latest bar) ---
    candle_on = False
    candle_tone = "neutral"
    candle_title = "CANDLE"
    candle_detail = ""
    candle_id = "hammer"
    o = float(last["open"])
    c = float(last["close"])
    h = float(last["high"])
    l = float(last["low"])
    full = h - l
    body = abs(c - o)
    if full > 0 and body >= 0:
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)
        # Prefer after short weakness / strength
        prior_weak = len(df) >= 4 and float(df["close"].iloc[-4]) > float(df["close"].iloc[-2])
        prior_strong = len(df) >= 4 and float(df["close"].iloc[-4]) < float(df["close"].iloc[-2])
        is_hammer = (
            body / full <= 0.35
            and lower_wick >= 2.0 * max(body, full * 0.05)
            and upper_wick <= max(body, full * 0.05) * 0.6
        )
        is_star = (
            body / full <= 0.35
            and upper_wick >= 2.0 * max(body, full * 0.05)
            and lower_wick <= max(body, full * 0.05) * 0.6
        )
        if is_hammer and (prior_weak or len(df) < 4):
            candle_on = True
            candle_tone = "bull"
            candle_title = "HAMR"
            candle_detail = "Hammer candle — long lower wick"
            candle_id = "hammer"
        elif is_star and (prior_strong or len(df) < 4):
            candle_on = True
            candle_tone = "bear"
            candle_title = "STAR"
            candle_detail = "Shooting star — long upper wick"
            candle_id = "shooting_star"
    signals.append(
        Signal(
            id=candle_id,
            title=candle_title,
            state="on" if candle_on else "off",
            tone=candle_tone,
            detail=candle_detail,
        )
    )

    # --- Named patterns (at most one note) ---
    signals.extend(_pattern_signals(df))
    return signals


SIGNAL_HELP_ITEMS = (
    ("GOLD X", "Golden cross — MA25 crossed above MA75 within the last ~20 daily bars."),
    ("DEATH X", "Death cross — MA25 crossed below MA75 within the last ~20 daily bars."),
    ("BB SQZ", "Bollinger bandwidth is in the lowest 20% of the recent lookback."),
    ("BB↑ / BB↓", "Close outside the upper (↑) or lower (↓) Bollinger Band."),
    ("RSI↑ / RSI↓", "RSI(14) ≥ 70 (hot ↑) or ≤ 30 (cold ↓)."),
    ("VOL", "Latest volume ≥ 2× the median of the prior 20 bars."),
    ("MACD↑ / MACD↓", "MACD crossed its signal line within the last ~3 daily bars."),
    ("HIST↑ / HIST↓", "MACD histogram flipped positive (↑) or negative (↓)."),
    ("PX>MA / PX<MA", "Close crossed above or below MA25 within the last ~3 daily bars."),
    ("GAP↑ / GAP↓", "Open gapped ≥ 1% versus the prior close."),
    ("52W↑ / 52W↓", "Close within ~1% of the 52-week high or low."),
    ("ENG↑ / ENG↓", "Latest candle body fully wraps the prior candle."),
    ("HAMR / STAR", "Hammer (bull) or shooting star (bear) wick candle."),
    ("2BOT / 2TOP / ASC△ / DESC△", "At most one pattern note."),
)


PATTERN_SIGNAL_IDS = frozenset(
    {"double_bottom", "double_top", "asc_triangle", "desc_triangle"}
)


@st.dialog("Signal guide")
def show_signals_help_dialog() -> None:
    """Modal help for every at-a-glance lamp."""
    st.caption("Daily conditions · green bullish · red bearish · amber caution")
    for title, body in SIGNAL_HELP_ITEMS:
        st.markdown(f"**{title}**")
        st.caption(body)


def inject_signals_help_icon() -> None:
    """
    Replace the Signals help button contents with Streamlit's real Ticker
    help SVG (stTooltipIcon / Lucide help-circle) so the glyphs match exactly.
    """
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"></circle>'
        '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"></path>'
        '<line x1="12" y1="17" x2="12.01" y2="17"></line>'
        "</svg>"
    )
    components.html(
        f"""
<script>
(function () {{
  const doc = window.parent.document;
  const mark = doc.querySelector(".sx-sig-help-mark");
  if (!mark) return;
  const host = mark.closest('[data-testid="stElementContainer"]');
  const next = host && host.nextElementSibling;
  const btn = next && next.querySelector("button");
  if (!btn) return;
  btn.innerHTML = {json.dumps(svg)};
  btn.setAttribute("aria-label", "Signal guide");
  btn.title = "Signal guide";
}})();
</script>
        """,
        height=0,
    )


def build_signals_html(signals: List[Signal]) -> str:
    """Right-rail lamp markup (active only). Help button is rendered separately."""
    core = [s for s in signals if s["id"] not in PATTERN_SIGNAL_IDS]
    patterns = [s for s in signals if s["id"] in PATTERN_SIGNAL_IDS and s["state"] == "on"]
    active = [s for s in core if s["state"] == "on"]
    if patterns:
        active.append(patterns[0])

    if not active:
        row_html = '<span class="sx-signal-empty">CLEAR</span>'
    else:
        chips: List[str] = []
        for s in active:
            tone = s["tone"] if s["tone"] in ("bull", "bear", "neutral") else "neutral"
            title = html.escape(s["title"])
            tip = html.escape(s["detail"]) if s["detail"] else title
            chips.append(
                f'<span class="sx-signal is-on tone-{tone}" title="{tip}">'
                f'<span class="sx-lamp" aria-hidden="true"></span>{title}</span>'
            )
        row_html = "".join(chips)

    note_html = ""
    if patterns and patterns[0]["detail"]:
        note_html = f'<div class="sx-signal-note">{html.escape(patterns[0]["detail"])}</div>'

    return (
        f'<div class="sx-signal-row">{row_html}</div>'
        f"{note_html}"
    )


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
    # Compact SpaceX mark (FMP serves a wordmark that collapses at icon size).
    "SPCX": "https://s3-symbol-logo.tradingview.com/spacex.svg",
}
# Display names when Nasdaq profile is missing / unhelpful
COMPANY_NAME_OVERRIDES = {
    "SPCX": "SpaceX",
    "ANT": "Anthropic",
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


def resolve_company_name(ticker: str, overview_name: str = "") -> str:
    """Prefer Nasdaq CompanyName, then known overrides, else the symbol."""
    symbol = ticker.strip().upper()
    name = (overview_name or "").strip()
    if name:
        return name
    if symbol in COMPANY_NAME_OVERRIDES:
        return COMPANY_NAME_OVERRIDES[symbol]
    return symbol

def build_chart(
    df: pd.DataFrame,
    *,
    show_ma5: bool,
    show_ma25: bool,
    show_ma75: bool,
    show_bb: bool,
) -> go.Figure:
    """
    Build an interactive Plotly candlestick chart.

    Volume is always shown in the lower pane; RSI(14) overlays that pane on a
    secondary axis. Line / freehand drawing tools are enabled in the mode bar.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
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

    ma_specs = (
        (show_ma5, "ma5", "MA5", COLOR_MA5, 1.2),
        (show_ma25, "ma25", "MA25", COLOR_MA25, 1.5),
        (show_ma75, "ma75", "MA75", COLOR_MA75, 1.4),
    )
    for enabled, col_name, label, color, width in ma_specs:
        if not enabled:
            continue
        ma = df.dropna(subset=[col_name])
        if ma.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=ma["date"],
                y=ma[col_name],
                name=label,
                line=dict(color=color, width=width),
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
        rsi_v = row["rsi14"] if "rsi14" in df.columns else float("nan")
        probe_custom.append(
            [
                f"${close_v:,.2f}",
                f"{float(ma_v):.2f}" if pd.notna(ma_v) else "—",
                f"{float(dev_v):+.2f}%" if pd.notna(dev_v) else "—",
                f"{vol_v:,.0f}",
                f"{float(rsi_v):.1f}" if pd.notna(rsi_v) else "—",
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
                "VOLUME: %{customdata[3]}<br>"
                "RSI: %{customdata[4]}"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    # Lower pane: volume always on + RSI on secondary axis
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
        secondary_y=False,
    )

    rsi = df.dropna(subset=["rsi14"])
    if not rsi.empty:
        fig.add_trace(
            go.Scatter(
                x=rsi["date"],
                y=rsi["rsi14"],
                name="RSI(14)",
                line=dict(color=COLOR_RSI, width=1.4),
                hoverinfo="skip",
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        for level in (30, 70):
            fig.add_trace(
                go.Scatter(
                    x=rsi["date"],
                    y=[level] * len(rsi),
                    name=f"RSI {level}",
                    line=dict(color=COLOR_RSI_GUIDE, width=1, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=2,
                col=1,
                secondary_y=True,
            )

    fig.update_layout(
        height=580,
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
        secondary_y=False,
    )
    fig.update_yaxes(
        range=[0, 100],
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color=COLOR_MUTED, size=9),
        fixedrange=True,
        title_text="",
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)

    return fig


def build_heatmap_figure(cells: List[HeatmapCell]) -> go.Figure:
    """Treemap: area = market cap, color = day-change %, in-cell signal chips."""
    labels: List[str] = []
    values: List[float] = []
    colors: List[float] = []
    texts: List[str] = []
    custom: List[List[str]] = []

    for cell in cells:
        ticker = cell["ticker"]
        change = cell["change_pct"]
        if change is None:
            change_label = "N/A"
            color_val = 0.0
        else:
            sign = "+" if change >= 0 else ""
            change_label = f"{sign}{change:.2f}%"
            color_val = float(change)

        sigs: List[HeatmapSignal] = list(cell.get("signals") or [])
        chips = [format_heatmap_signal_chip(s) for s in sigs[:HEATMAP_SIGNAL_DISPLAY_MAX]]
        extra = len(sigs) - HEATMAP_SIGNAL_DISPLAY_MAX
        if extra > 0:
            chips.append(f"[+{extra}]")
        # One chip per line so each stays inside the tile as a small box
        chip_block = "<br>".join(chips)
        hover_bits = []
        for s in sigs:
            tone = s.get("tone") or "neutral"
            tag = {"bull": "bull", "bear": "bear"}.get(tone, "warn")
            hover_bits.append(f"{format_heatmap_signal_chip(s)} ({tag})")
        sig_hover = "<br>".join(hover_bits) if hover_bits else "—"

        labels.append(ticker)
        values.append(float(cell["size"]))
        colors.append(color_val)
        if chip_block:
            texts.append(f"{ticker}<br>{change_label}<br>{chip_block}")
        else:
            texts.append(f"{ticker}<br>{change_label}")
        custom.append([ticker, change_label, cell["cap_label"], sig_hover])

    # Symmetric color range around 0 so flat days stay neutral
    finite = [c for c, cell in zip(colors, cells) if cell["change_pct"] is not None]
    if finite:
        peak = max(abs(min(finite)), abs(max(finite)), 1.0)
    else:
        peak = 1.0

    fig = go.Figure(
        go.Treemap(
            labels=labels,
            parents=[""] * len(labels),
            values=values,
            text=texts,
            textinfo="text",
            textfont=dict(family="IBM Plex Mono, monospace", size=11, color="#FFFFFF"),
            customdata=custom,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Day change: %{customdata[1]}<br>"
                "Market cap: %{customdata[2]}<br>"
                "Signals:<br>%{customdata[3]}<extra></extra>"
            ),
            marker=dict(
                colors=colors,
                colorscale=[
                    [0.0, COLOR_BEAR],
                    [0.5, COLOR_HEAT_NEUTRAL],
                    [1.0, COLOR_BULL],
                ],
                cmid=0.0,
                cmin=-peak,
                cmax=peak,
                line=dict(width=2, color=COLOR_BG),
                pad=dict(t=6, l=6, r=6, b=6),
            ),
            pathbar=dict(visible=False),
        )
    )
    fig.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor=COLOR_BG,
        plot_bgcolor=COLOR_BG,
        font=dict(family="IBM Plex Mono, monospace", color=COLOR_MUTED, size=12),
    )
    return fig


def render_favorites_heatmap(favorites: List[str]) -> None:
    """Full-main favorites treemap: size = mkt cap, color = day change + signal chips."""
    st.markdown(
        '<div class="sx-heat-head"><strong>Heatmap</strong>'
        " · size = market cap · color = day change"
        " · chips [▲ bull / ▼ bear / ◆ caution] · click a cell</div>",
        unsafe_allow_html=True,
    )
    if not favorites:
        st.info("Add favorites in the left menu to build the heatmap.")
        return

    with st.spinner("BUILDING HEATMAP…"):
        cells = build_heatmap_cells_cached(tuple(favorites))

    if not cells:
        st.info("No heatmap data yet.")
        return

    fig = build_heatmap_figure(cells)
    event = st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        key="favorites_heatmap",
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False, "responsive": True},
    )

    # Treemap selection → open that ticker on the chart
    points = []
    selection = getattr(event, "selection", None)
    if selection is not None:
        points = getattr(selection, "points", None) or []
        if isinstance(selection, dict):
            points = selection.get("points") or []
    if points:
        point = points[0] if isinstance(points, list) else points
        picked = ""
        if isinstance(point, dict):
            custom = point.get("customdata")
            if isinstance(custom, (list, tuple)) and custom:
                picked = str(custom[0]).strip().upper()
            elif point.get("label"):
                picked = str(point["label"]).strip().upper()
        if picked and picked in {c["ticker"] for c in cells}:
            _open_ticker_from_heatmap(picked)
            st.session_state.pop("favorites_heatmap", None)
            st.rerun()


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
    signals: Optional[List[Signal]] = None,
    company_name: str = "",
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
        # Hide the wrap entirely when the CDN has no logo for this ticker
        icon_html = (
            f'<span class="sx-ticker-icon-wrap">'
            f'<img class="sx-ticker-icon" src="{html.escape(icon_url, quote=True)}" '
            f'alt="" width="42" height="42" '
            f'style="width:42px!important;height:42px!important;max-width:none!important;'
            f'object-fit:fill!important;display:block!important;" '
            f'onerror="this.parentElement.remove()" />'
            f"</span>"
        )
    else:
        icon_html = ""

    display_name = html.escape(resolve_company_name(ticker, company_name))
    symbol = html.escape(ticker.strip().upper())
    signals_html = build_signals_html(signals or [])

    col_main, col_sig = st.columns([3.6, 1.0], gap="large")
    with col_main:
        # Keep HTML flush-left so Markdown does not treat it as a code block
        st.markdown(
            (
                f'<div class="sx-hero">'
                f'<div class="sx-hero-main">'
                f'<div class="sx-ticker-row">'
                f"{icon_html}"
                f'<span class="sx-company-title">{display_name}</span>'
                f'<span class="sx-ticker-code">[{symbol}]</span>'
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
                f"</div>"
            ),
            unsafe_allow_html=True,
        )
    with col_sig:
        _, head_l, head_q = st.columns([1.2, 2.4, 0.55], vertical_alignment="center")
        with head_l:
            st.markdown(
                '<div class="sx-signals-title">Signals</div>',
                unsafe_allow_html=True,
            )
        with head_q:
            st.markdown('<div class="sx-sig-help-mark"></div>', unsafe_allow_html=True)
            if st.button(
                "?",
                key="signals_help_btn",
                type="tertiary",
            ):
                show_signals_help_dialog()
            inject_signals_help_icon()
        st.markdown(
            f'<div class="sx-hero-signals">{signals_html}</div>',
            unsafe_allow_html=True,
        )


def _format_per(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}x"


def _format_eps_display(raw: str, value: Optional[float] = None) -> str:
    text = str(raw or "").strip()
    if text and not _is_blank(text):
        return text if text.startswith("$") else text
    if value is None:
        return "—"
    return f"${value:.2f}"


def _outlook_block_html(title: str, period: Dict[str, str]) -> str:
    label = html.escape(period.get("label") or "—")
    consensus = html.escape(period.get("consensus") or "—")
    range_s = html.escape(period.get("range") or "—")
    return (
        f'<div class="sx-fin-outlook-block">'
        f'<div class="sx-fin-outlook-title">{html.escape(title)} · {label}</div>'
        f'<div class="sx-fin-outlook-row"><span>Consensus</span>{consensus}</div>'
        f'<div class="sx-fin-outlook-row"><span>Range (H/L)</span>{range_s}</div>'
        f"</div>"
    )


def render_company_tab(ticker: str) -> None:
    """Readable company overview: profile, key stats, then Shikiho-style financials."""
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
        '<div class="sx-chart-label">Financials</div>',
        unsafe_allow_html=True,
    )
    try:
        financials = fetch_quarterly_financials(ticker)
        earnings = fetch_earnings(ticker)
        financials = _attach_surprise(financials, earnings)
        forecast = fetch_earnings_forecast(ticker)
        per_value = compute_trailing_per(
            overview.get("previous_close", ""), financials
        )

        latest_fq = "—"
        latest_eps = "—"
        latest_sales = "—"
        ttm_eps = None
        if not financials.empty:
            latest = financials.iloc[0]
            latest_fq = str(latest.get("FQ") or "—")
            latest_eps = _format_eps_display(
                str(latest.get("EPS") or ""),
                latest.get("eps_value") if "eps_value" in financials.columns else None,
            )
            latest_sales = str(latest.get("Revenue") or "—")
            eps_vals = [
                float(v)
                for v in financials["eps_value"].head(4).tolist()
                if v is not None and not (isinstance(v, float) and pd.isna(v))
            ]
            if len(eps_vals) == 4:
                ttm_eps = sum(eps_vals)

        per_text = html.escape(_format_per(per_value))
        eps_sub = (
            f"TTM {_format_eps_display('', ttm_eps)}"
            if ttm_eps is not None
            else "Trailing four quarters"
        )
        head_html = (
            f'<div class="sx-fin-head">'
            f'<div><div class="sx-fin-kpi-label">Latest FQ</div>'
            f'<div class="sx-fin-kpi-value">{html.escape(latest_fq)}</div>'
            f'<div class="sx-fin-kpi-sub">Sales {html.escape(latest_sales)}</div></div>'
            f'<div><div class="sx-fin-kpi-label">PER</div>'
            f'<div class="sx-fin-kpi-value">{per_text}</div>'
            f'<div class="sx-fin-kpi-sub">Trailing</div></div>'
            f'<div><div class="sx-fin-kpi-label">EPS</div>'
            f'<div class="sx-fin-kpi-value">{html.escape(latest_eps)}</div>'
            f'<div class="sx-fin-kpi-sub">{html.escape(eps_sub)}</div></div>'
            f"</div>"
        )
        st.markdown(
            f'<div class="sx-fin-card">{head_html}</div>',
            unsafe_allow_html=True,
        )

        if financials.empty:
            st.info("No quarterly financials available.")
        else:
            display = financials[
                ["FQ", "Ended", "Revenue", "EPS", "Consensus", "Surprise %"]
            ].copy()
            display = display.rename(
                columns={
                    "Revenue": "Sales",
                    "Consensus": "Consensus EPS",
                }
            )
            display["Consensus EPS"] = display["Consensus EPS"].replace("", "—")
            display["Surprise %"] = display["Surprise %"].replace("", "—")
            st.dataframe(display, use_container_width=True, hide_index=True)

        outlook_html = (
            f'<div class="sx-fin-card" style="margin-top:0.85rem">'
            f'<div class="sx-fin-outlook" style="border-top:none;padding-top:0;margin-top:0">'
            f'{_outlook_block_html("Next Quarter", forecast.get("quarter") or {})}'
            f'{_outlook_block_html("Fiscal Year", forecast.get("year") or {})}'
            f"</div>"
            f'<div class="sx-fin-note">'
            f"* Range is analyst High/Low (not company guidance)."
            f"</div>"
            f"</div>"
        )
        st.markdown(outlook_html, unsafe_allow_html=True)
    except (requests.RequestException, FileNotFoundError, ValueError, KeyError) as exc:
        st.error(f"Unable to load financials: {exc}")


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
        initial_sidebar_state="expanded",
    )
    inject_styles()
    apply_favorites_order_request()
    apply_forget_request()

    if "active_ticker" not in st.session_state:
        initial = st.session_state.get("ticker_input") or DEFAULT_TICKER
        if isinstance(initial, str) and initial.strip():
            st.session_state["active_ticker"] = initial.strip().upper()
        else:
            st.session_state["active_ticker"] = DEFAULT_TICKER
    if "ticker_input" not in st.session_state:
        st.session_state["ticker_input"] = st.session_state["active_ticker"]
    # Re-assert selectbox value from active ticker so interval / overlay
    # reruns cannot snap the listbox back to options[0] (often SPCX).
    elif st.session_state.get("ticker_input") != st.session_state.get("active_ticker"):
        st.session_state["ticker_input"] = st.session_state["active_ticker"]

    # Persist overlay toggles across ticker changes / sidebar reruns
    if "chart_overlays" not in st.session_state:
        st.session_state["chart_overlays"] = list(DEFAULT_OVERLAYS)
    else:
        # Drop removed options (e.g. Volume) and keep only known overlays
        allowed = set(OVERLAY_OPTIONS)
        cleaned = [o for o in st.session_state["chart_overlays"] if o in allowed]
        st.session_state["chart_overlays"] = cleaned
    if "chart_interval" not in st.session_state:
        st.session_state["chart_interval"] = "Day"
    if "view_mode" not in st.session_state:
        st.session_state["view_mode"] = VIEW_MODE_CHART

    render_favorites_sidebar()
    render_header()

    if st.session_state.get("view_mode") == VIEW_MODE_HEATMAP:
        render_favorites_heatmap(load_ticker_favorites())
        st.markdown(
            """
<div class="sx-footer">
  Built by Aphelion SI Lab
  &nbsp;·&nbsp;
  Source · <a href="https://www.nasdaq.com/" target="_blank" rel="noopener">Nasdaq.com</a>
  public API &nbsp;·&nbsp; Not investment advice
</div>
            """,
            unsafe_allow_html=True,
        )
        return

    history = load_ticker_history()
    options = build_ticker_options(history)

    col_ticker, col_btn = st.columns([4.6, 0.85], vertical_alignment="bottom")
    with col_ticker:
        selected = st.selectbox(
            "Ticker",
            options=options,
            key="ticker_input",
            help="Pick a recent ticker or type a new one. Open the list and click ✕ to remove history.",
            accept_new_options=True,
            on_change=_normalize_ticker_input,
        )
    with col_btn:
        launched = st.button("Launch", use_container_width=True, type="secondary")

    if launched and isinstance(selected, str) and selected.strip():
        _set_active_ticker(selected)

    # ✕ on the right of each history row inside the selectbox dropdown
    inject_selectbox_forget_buttons(history)

    ticker = (st.session_state.get("active_ticker") or DEFAULT_TICKER).strip().upper()
    if not ticker:
        st.warning("Enter a ticker symbol.")
        return

    company_name = ""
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
        try:
            company_name = fetch_company_overview(ticker).get("name", "") or ""
        except Exception:  # noqa: BLE001 — hero still renders with overrides / ticker
            company_name = ""

    # Persist history only when the active ticker actually changes
    if st.session_state.get("_remembered_ticker") != ticker:
        remember_ticker(ticker)
        st.session_state["_remembered_ticker"] = ticker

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
    # Daily at-a-glance lamps sit in the hero's right rail (keeps the chart higher)
    render_hero(
        ticker,
        last,
        change,
        change_pct,
        ma25_dev,
        icon_url=icon_url,
        signals=compute_signals(daily_ind),
        company_name=company_name,
    )

    tab_chart, tab_company = st.tabs(["Chart", "Company"])

    with tab_chart:
        overlay_options = list(OVERLAY_OPTIONS)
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
        show_ma5 = "MA 5" in selected
        show_ma25 = "MA 25" in selected
        show_ma75 = "MA 75" in selected
        show_bb = "Bollinger" in selected

        bars = resample_ohlcv(daily, interval)
        bars = add_indicators(bars)
        df = trim_display_window(bars, interval)

        if df.empty:
            st.error("No bars available for this interval.")
        else:
            st.markdown(
                f'<div class="sx-chart-label">Price History · {interval_label} Candles'
                " · pan · draw from toolbar · hover for close / MA25 DEV / RSI</div>",
                unsafe_allow_html=True,
            )
            fig = build_chart(
                df,
                show_ma5=show_ma5,
                show_ma25=show_ma25,
                show_ma75=show_ma75,
                show_bb=show_bb,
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
                        "ma5",
                        "ma25",
                        "ma75",
                        "ma25_dev",
                        "rsi14",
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
                    "MA5",
                    "MA25",
                    "MA75",
                    "MA25_DEV_%",
                    "RSI14",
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
  Built by Aphelion SI Lab
  &nbsp;·&nbsp;
  Source · <a href="https://www.nasdaq.com/" target="_blank" rel="noopener">Nasdaq.com</a>
  public API &nbsp;·&nbsp; Not investment advice
</div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
