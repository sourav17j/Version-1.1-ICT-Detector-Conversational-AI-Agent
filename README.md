# ICT Reversal AI Detector V5 — Forex + Crypto

## What's new
- Instrument selector includes 28 major/minor Forex pairs.
- Broad crypto symbol list using USDT quote pairs, plus BTC/ETH USD and USDC pairs.
- Custom symbol entry remains available.
- Existing screenshot analysis, ICT assistant, and checklist are retained.

## Important
The symbol selector is a list of instrument labels only. It does not create a live market-data feed,
guarantee that a broker/exchange lists every symbol, or automatically fetch candles. Use the exact
symbol format supported by your chart/data provider (for example BTCUSDT vs BTC/USDT).

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `GEMINI_API_KEY` in Streamlit Secrets before using AI analysis.
