ICT Reversal AI Detector — Symbol Selector Fix

Why EURUSD appeared to be the only symbol:
- EURUSD was the default first option.
- The previous selector was inside the Streamlit sidebar, which is collapsed by default on some mobile screens.
- This version moves the searchable selector onto the main page.

Included:
- 28 major/minor forex pairs (no exotic pairs)
- Gold/silver and common indices
- Broad crypto symbol list
- Custom symbol option
- Gemini prompt checks the visible chart ticker against the selected symbol.

Deploy:
1. Replace app.py and requirements.txt in your GitHub repository with these files.
2. Commit/push the changes.
3. In Streamlit Community Cloud, open Manage app → Reboot app (or wait for redeploy).
4. Refresh the page. The instrument selector appears above the tabs.
5. Type a ticker into the selector to search.

Note: Listing a symbol does not guarantee a broker/data-feed connection. This app analyzes uploaded screenshots; it does not fetch live prices.
