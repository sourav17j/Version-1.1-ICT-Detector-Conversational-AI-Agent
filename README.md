# ICT Reversal AI Detector V2 — Advanced Android

An Android-friendly Streamlit app for screenshot-assisted ICT/SMC chart review, an interactive ICT Q&A agent, a manual A+ checklist, and Gemini model fallback.

## Included
- Entry timeframe chart upload (M1/M5/M15)
- Optional context chart and separate H4/Daily HTF screenshot
- Gemini vision analysis with configurable model order and transient-error retry
- Fallback to subsequent configured models after overload/quota/model errors
- Strict A+ gate: no A+ verdict without separate HTF screenshot, liquidity raid, displacement, MSS/CHOCH, entry zone, invalidation and target
- Chat-style ICT agent using the latest report as context
- Manual checklist and Streamlit Android deployment guide

## Install / run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Set `GEMINI_API_KEY` as an environment variable or Streamlit secret. Do not commit API keys.

## Streamlit Cloud secrets
Create `.streamlit/secrets.toml` (do not commit it):
```toml
GEMINI_API_KEY = "YOUR_API_KEY"
GEMINI_MODELS = "gemini-2.5-flash,gemini-2.0-flash,gemini-2.0-flash-lite"
```
The model list is configurable because availability, model names, quotas, and free-tier access can vary. Confirm current model IDs in Google AI Studio / official Gemini API documentation for your account. If a model is not enabled, remove it or replace it.

## Android deployment
1. Push the project to GitHub.
2. Deploy `app.py` on Streamlit Community Cloud.
3. Add secrets in the Streamlit app settings.
4. Open the deployed URL in Chrome on Android.
5. Use Chrome menu → Add to Home screen.

## Important limitations
- This is screenshot-based AI assistance, not a deterministic market-data engine.
- No tick-level OHLC reconstruction, backtesting, live feed, broker execution, or guaranteed signal accuracy is included.
- Candle colors and chart labels may be misread by vision models. Manually verify prices, swing points, liquidity, FVG/OB zones, session and invalidation.
- The A+ gate is a conservative text-field gate. It cannot independently prove that the model's visual interpretation is correct.
- This is educational software, not financial advice. Trading involves substantial risk.
