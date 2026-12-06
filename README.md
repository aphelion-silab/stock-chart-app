# ORBIT / CHART

A Streamlit stock chart app with a SpaceX-inspired black UI.

Default ticker is **SPCX** (SpaceX). Price history comes from the Nasdaq.com public API. The UI has **Chart** and **Company** tabs, Day / Week / Month candlesticks, optional MA25 / Bollinger Bands / volume, Plotly drawing tools, and a ticker listbox with recent history.

## Features

- **Ticker listbox** — default **SPCX**; type a new symbol or pick from history (up to 10). Open the list and click **✕** on a row to remove that symbol from history.
- **Seeded history** — when history is empty, seeds the Magnificent Seven plus Anthropic: `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`, `META`, `TSLA`, `ANT`. Successful lookups update the list.
- **Chart tab** — candlesticks (Day / Week / Month), toggles for MA25, Bollinger Bands (25 ± 2σ), and volume. Hover shows OHLC / MA25 / MA25 DEV. Draw **lines** or **freehand**; erase shapes from the toolbar (no rectangle / circle tools).
- **Company tab** — profile (name, sector, industry, region, website, short description), key figures (market cap, previous close, 52-week range, volume, 1Y target, dividend / yield), then an earnings-surprise table (EPS vs consensus).
- **Hero** — last close, daily change, MA25 deviation, and ticker icon (FMP logos; SPCX uses a SpaceX mark override).
- **Offline-friendly** — live Nasdaq responses are cached under `.cache/`; the app falls back to cache when the network fails.

## Requirements

- Python 3.9+
- Internet access (to fetch Nasdaq / logo data)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically.

To stop a local server: close the terminal, or run `./stop-streamlit.command` on macOS.

## Usage

1. Keep **SPCX** or choose / type another ticker, then press **Launch** (changing the ticker also refreshes).
2. On **Chart**, pick an interval and overlay toggles; use the Plotly toolbar to draw or erase.
3. On **Company**, review profile, key figures, and earnings surprise.
4. Open the ticker list and click **✕** to drop a symbol from history.

## Files

| File | Role |
| --- | --- |
| `app.py` | App logic, Nasdaq fetch, chart / company UI |
| `.streamlit/config.toml` | Streamlit dark theme |
| `requirements.txt` | Python dependencies |
| `stop-streamlit.command` | Helper to stop local Streamlit on macOS |
| `README.md` | This guide |
| `.cache/` | Local API cache and ticker history (gitignored) |

## Notes

- Data comes from the Nasdaq.com public API; availability and terms may change.
- Logo URLs are third-party CDNs and may be missing for some symbols (the icon hides on error).
- For learning / demo use only — not investment advice.
