# ICT Reversal AI Detector — Free-tier Android Streamlit

A mobile-friendly Streamlit app for TradingView M15 screenshot review. It combines:
- OpenCV pixel heuristics (approximate candle-colored columns and screenshot quality).
- Google Gemini image understanding for cautious ICT interpretation.
- A fail-closed A+ gate.
- Annotated screenshot and downloadable JSON report.

> This is a replacement starter project, not a direct patch of your deployed app: the original source code was not attached.

## 1. AI provider and free-tier reality

Default model ID: `gemini-3.8-flash` (configurable in the sidebar or `GEMINI_MODEL` environment variable).

Google documents image input for Gemini models and a Gemini API free tier for eligible projects. Free access is not unlimited or guaranteed for every Google account/project. RPM, TPM, and requests/day can vary by model, project, region, and eligibility; check your live **Google AI Studio → Rate limits** page. A model can be image-capable yet unavailable to a particular key/project or have a zero/unavailable free quota.

- Image input: https://docs.cloud.google.com/gemini/platform/models/capabilities/image-understanding
- Gemini API setup: https://ai.google.dev/gemini-api/docs/get-started
- Pricing/free tier: https://ai.google.dev/gemini-api/docs/pricing
- Rate limits: https://ai.google.dev/gemini-api/docs/rate-limits
- Model list: https://ai.google.dev/gemini-api/docs/models

No OpenAI package or key is used. The app never automatically falls back to a paid model. If credentials, model access, or quota fail, it displays an error and produces no AI report.

Google may change model IDs and free-tier eligibility. If the default is unavailable, select a currently supported image-capable model that is shown as free for your own project in AI Studio. Do not assume a model is free just because it appears in a model list.

## 2. ICT evidence and strict gate

All of these are required for `A+ CANDIDATE — MANUAL VALIDATION REQUIRED`:
1. BSL or SSL raid.
2. Directional displacement.
3. MSS.
4. At least one of FVG, IFVG, or Order Block.
5. Verified Daily or H4 sponsorship aligned with direction.
6. Displacement and MSS direction must agree with market direction.

If any are missing, unclear, or conflicting, output is `WAIT — NOT CONFIRMED / NO TRADE`.

An M15 screenshot alone cannot prove Daily/H4 sponsorship. Supply context in the HTF text field only if you actually inspected it. Text supplied by the user is still context, not independently verified chart data.

## 3. Implemented vs experimental

### Implemented
- PNG/JPG/WEBP upload, size checks, screenshot dimensions and sharpness heuristic.
- OpenCV HSV pixel scan for likely green/red candle columns.
- Gemini vision request with JSON response expectation.
- Eight ICT profile prompts and fields: HTF PD Array, Liquidity Raid, Judas Swing, Turtle Soup, SMT, FVG/IFVG, Order Block, and Market Maker Buy/Sell.
- Fail-closed mandatory evidence gate.
- Mobile-first layout, annotated image, JSON download.
- Missing-key, quota/rate-limit, permission, model-not-found, and malformed-response handling.

### Experimental / not guaranteed
- Candle-column pixel detection is heuristic and can be confused by indicators, colored UI, chart themes, and overlays.
- AI interpretation of raid, displacement, MSS, FVG, IFVG, OB, SMT, and market-maker models is visual and fallible.
- The app does not calculate exact OHLC or convert pixels to prices.
- It does not compute exact swing prices, entry/SL/TP prices, IRL/ERL price levels, or statistical confidence.
- The annotation deliberately does not draw arbitrary levels or AI-invented boxes. It displays only a status banner and tiny approximate pixel-column ticks.
- It is not backtested, does not provide a win rate, and is not an execution engine.

## 4. Get a Gemini API key on Android

1. Open https://aistudio.google.com/apikey in Chrome.
2. Sign in and create an API key for a project eligible for the Gemini API free tier.
3. Open https://aistudio.google.com/rate-limit and check the actual limits/availability for your project and chosen model.
4. Keep the key private. Never paste it into `app.py`, GitHub, screenshots, or chat.

## 5. Deploy from Android Chrome

You do not need Windows or a PC.

### A. Upload project to GitHub
1. Download and extract `ICT_Reversal_AI_Detector_FREE_ANDROID.zip` using Android Files or another ZIP extractor.
2. In Chrome, open https://github.com and sign in.
3. Create a new repository, e.g. `ict-reversal-ai-detector`. Keep it public if you want the simplest Community Cloud deployment.
4. In the repository, choose **Add file → Upload files**.
5. Upload `app.py`, `requirements.txt`, `README.md`, `.gitignore`, and the `.streamlit` folder including `secrets.toml.example`. If GitHub mobile does not show hidden files, upload `.gitignore` and the `.streamlit` folder through the browser's desktop-site mode or GitHub's file editor.
6. Commit the files to the repository root.

### B. Deploy on Streamlit Community Cloud
1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app**, choose your repository and branch, and set main file path to `app.py`.
3. Deploy.
4. In the app dashboard, open **Settings → Secrets**.
5. Add the following TOML (replace the placeholder with your real key):

   ```toml
   GEMINI_API_KEY = "YOUR_REAL_GEMINI_API_KEY"
   GEMINI_MODEL = "gemini-3.8-flash"
   ```
6. Save secrets and reboot/redeploy the app.
7. Open the Streamlit URL in Android Chrome, upload an M15 screenshot, enter any genuine HTF context, and tap Analyze.

The app also reads `GEMINI_MODEL` from the environment, but the sidebar model field is the primary in-app override. The secret key is only read server-side.

## 6. Local run (optional)

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
streamlit run app.py
```

Set `GEMINI_API_KEY` in the environment or `.streamlit/secrets.toml`.

## 7. Secrets

For Streamlit Cloud, use the dashboard's Secrets panel. `.streamlit/secrets.toml.example` is a template only and must never contain a real key. Do not rename it to `secrets.toml` and commit it.

## 8. Troubleshooting

- **Missing key:** add `GEMINI_API_KEY` in Streamlit app Settings → Secrets.
- **429 / quota:** wait for the reset window and inspect AI Studio rate limits. The app does not retry indefinitely.
- **403 / free tier unavailable:** project/account may not be eligible; check AI Studio billing/tier and project restrictions. Do not assume creating another key fixes eligibility.
- **404 / model unavailable:** use the model list and select a currently supported image-capable model accessible to your project.
- **Poor chart reading:** upload a clear full chart screenshot with visible candles and minimal overlays.
- **A+ never appears:** this is intentional when one or more mandatory conditions are unverified. A single sweep is not enough.

## 9. ChatGPT-style ICT agent

The app includes an in-app conversational ICT assistant:
- Ask general ICT/SMC education questions.
- Ask follow-up questions about the most recent detector report.
- The assistant receives a compact summary of the latest report as context.
- Conversation history is kept in Streamlit session state while the session remains active.
- Use **Clear chat** to reset the conversation.
- It uses the same `GEMINI_API_KEY` and configured Gemini model as image analysis; it does not use an OpenAI key.
- Chat requests consume the same project/model quota as chart-analysis requests. Free-tier limits are not unlimited.
- If Gemini quota, permission, or availability errors occur, the app reports them and does not silently switch models.

The agent is educational. It does not fetch live prices or news, place trades, or turn uncertain chart evidence into a confirmed setup.

## Disclaimer

For educational analysis only. Not financial advice. Trading involves substantial risk. The output is not a trade instruction, and the app makes no claim of profitability or win rate.
