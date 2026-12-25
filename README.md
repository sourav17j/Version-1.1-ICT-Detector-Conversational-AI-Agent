# ICT Reversal AI Detector V4 – Automatic Gemini Backups

## What's new
- Uses Google's `google-genai` SDK.
- Discovers Gemini models returned by the API key's `client.models.list()` endpoint.
- Filters for models that support `generateContent` when capability metadata is supplied.
- Tries Flash-Lite/Flash models first, then other listed Gemini generation models.
- Continues to the next model on model-not-found (404), quota/rate limit (429), overload (503), timeout, and other model-specific errors.
- Optional `GEMINI_MODELS` lets you set preferred model IDs; leave it unset for automatic discovery.
- Preserves the chart analyzer, ICT chat assistant, and A+ checklist.

## Deploy
1. Replace `app.py` and `requirements.txt` in your Streamlit/GitHub project with these files.
2. In Streamlit app Settings → Secrets, add:

```toml
GEMINI_API_KEY = "YOUR_GOOGLE_AI_STUDIO_API_KEY"
```

3. Leave `GEMINI_MODELS` unset to use automatic discovery, or set a comma-separated preference list.
4. Reboot/redeploy the Streamlit app and clear browser cache if the old version remains visible.

## Important
The app can only try models that Google lists for the API key/project. Automatic fallback cannot bypass invalid API keys, disabled API access, account/region restrictions, or exhausted quota across every available model. Free-tier quota and model availability vary by project and can change. Chart interpretation remains AI-assisted; verify levels and risk manually. The app does not place trades.
