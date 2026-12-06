# ORBIT / CHART

A Streamlit stock chart app with a SpaceX-inspired black UI.

Default ticker is **SPCX** (SpaceX). Price history comes from the Nasdaq.com public API. The UI has a left **Favorites** sidebar, an at-a-glance **Signals** strip, **Chart** and **Company** tabs, Day / Week / Month candlesticks, optional MA5 / MA25 / MA75 / Bollinger overlays, always-on volume + RSI, Plotly drawing tools, and a ticker listbox with recent search history.

## Features

- **Favorites sidebar** — left menu for saved tickers (click updates the main chart in place — no new tab; drag **⠿** / the ticker to reorder; hover a row and click **✕** to remove; **Add SYMBOL** saves the ticker on the main chart). Persisted in `.cache/ticker_favorites.json`. When empty, seeds Mag7 + SPCX + Anthropic: `AAPL`, `MSFT`, `GOOGL`, `AMZN`, `NVDA`, `META`, `TSLA`, `SPCX`, `ANT`.
- **Heatmap** — top of the left menu toggles a full-main treemap of favorites: **size = market cap** (with a readable minimum tile size), **color = day change %**, plus in-cell **signal chips** like `[▼DEATH X]` / `[▲PX>MA]` / `[◆BB SQZ]` (▲ bull · ▼ bear · ◆ caution). Click a cell to open that ticker on the chart.
- **Ticker listbox (history)** — default **SPCX**; type a new symbol or pick from recent searches (up to 10). Successful lookups update this list automatically. Open the list and click **✕** on a row to remove that symbol from history only (favorites are unchanged).
- **Signals** — color lamps in the hero’s right rail (green bullish / red bearish / amber caution): golden / death cross, Bollinger squeeze / break, RSI, volume spike, MACD cross / hist flip, price×MA25, gap, 52-week high/low, engulfing, hammer / shooting star, and at most one pattern note. Shows `CLEAR` when nothing fires. The Ticker-identical help icon opens the Signal guide modal. Chart overlays stay separate for confirmation.
- **Chart tab** — candlesticks (Day / Week / Month, all ~2Y), toggles for MA5 / MA25 / MA75 (red-family lines) and Bollinger Bands (25 ± 2σ). Volume is always shown in the lower pane with RSI(14) overlaid (30 / 70 guides). Hover shows close / MA25 / MA25 DEV / volume / RSI. Draw **lines** or **freehand**; erase shapes from the toolbar (no rectangle / circle tools).
- **Company tab** — profile (name, sector, industry, region, website, short description), key figures (market cap, previous close, 52-week range, volume, 1Y target, dividend / yield), then a Shikiho-style financials card: trailing PER, latest FQ sales/EPS, ~2Y quarterly sales & EPS with FQ labels and consensus/surprise when available, plus next-quarter / FY outlook (consensus EPS and analyst High–Low range — not company guidance).
- **Hero** — company name with `[TICKER]`, last close, daily change, MA25 deviation, and ticker icon (FMP logos; SPCX uses a SpaceX mark override).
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

1. In the left favorites list, click a symbol to load it. Hover a row and click **✕** to remove. **Add SYMBOL** saves whatever is on the main chart.
2. Press **Heatmap** at the top of the left menu to replace the main pane with a favorites treemap (size = market cap, color = day change). Click a cell to open that ticker; press **Heatmap** again to return.
3. Keep **SPCX** or choose / type another ticker in the top listbox, then press **Launch** (changing the ticker also refreshes). This updates search history, not favorites.
4. Check the color **Signals** on the right of the price for lit lamps and an optional pattern note; use the small **?** for the legend if needed.
5. On **Chart**, pick an interval and overlay toggles; use the Plotly toolbar to draw or erase.
6. On **Company**, review profile, key figures, and the financials card (PER, sales, EPS, consensus, High/Low range).
7. Open the ticker listbox and click **✕** to drop a symbol from search history.

## Files

| File | Role |
| --- | --- |
| `app.py` | App logic, Nasdaq fetch, chart / company UI, favorites sidebar |
| `.streamlit/config.toml` | Streamlit dark theme |
| `requirements.txt` | Python dependencies |
| `stop-streamlit.command` | Helper to stop local Streamlit on macOS |
| `README.md` | This guide |
| `.cache/` | Local API cache, `ticker_history.json`, and `ticker_favorites.json` (gitignored) |

## Notes

- Data comes from the Nasdaq.com public API; availability and terms may change.
- Logo URLs are third-party CDNs and may be missing for some symbols (the icon hides on error).
- For learning / demo use only — not investment advice.
