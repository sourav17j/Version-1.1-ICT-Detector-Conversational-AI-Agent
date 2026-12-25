ICT Reversal AI Detector V3 Fixed
================================

Files
- app.py: Streamlit ICT chart analyzer and ICT AI chat assistant
- requirements.txt: Python dependencies

Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:
   pip install -r requirements.txt
4. Set your Gemini API key:
   Windows PowerShell: $env:GEMINI_API_KEY="YOUR_API_KEY"
   macOS/Linux: export GEMINI_API_KEY="YOUR_API_KEY"
5. Start the app:
   streamlit run app.py

Streamlit Community Cloud
1. Upload these files to a GitHub repository.
2. Deploy app.py in Streamlit Community Cloud.
3. In App settings > Secrets, add:
   GEMINI_API_KEY = "YOUR_GOOGLE_AI_STUDIO_API_KEY"
   GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-2.5-flash-lite,gemini-2.0-flash-lite"

Important
- The first configured model is gemini-3.5-flash-lite, as suggested by the 404 message supplied by the user.
- Model availability varies by API key, project, region, and current Google API support. If a fallback is unavailable, the app skips it and tries the next model.
- If every model fails, check the API key, model access, quota, and current model IDs available to your Google AI Studio project.
- Chart analysis is AI-assisted, not tick-accurate. Verify all prices and trade decisions manually. No trades are placed by this app.
