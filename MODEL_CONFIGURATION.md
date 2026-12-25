# Gemini model configuration

The app uses a configurable ordered list (`GEMINI_MODELS`) instead of claiming that any particular model is always available on the free tier.

Recommended process:
1. Check Google AI Studio / Gemini API documentation for models currently available to your API key and region.
2. Put the preferred fast vision-capable model first.
3. Add two or more compatible fallback model IDs after it.
4. Keep the list comma-separated in Streamlit Secrets.

Fallback behavior:
- One retry is attempted for transient service overload / 5xx-like failures.
- On quota, model, or other request failures, the app proceeds to the next configured model.
- Authentication/permission errors stop early because changing models will not repair an invalid key or missing permission.
- Fallback is best-effort: all models may share a quota pool or be unavailable.
