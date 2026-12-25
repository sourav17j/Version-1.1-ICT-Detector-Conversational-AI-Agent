import os, json, re, time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import streamlit as st
from PIL import Image
import google.generativeai as genai

APP_TITLE = "ICT Reversal AI Detector V3 Fixed"
# The first model is the replacement named in the user's Gemini 404 message.
# Fallbacks are attempted only if available to the configured API key.
DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
]
TRANSIENT_MARKERS = ("503", "502", "504", "overloaded", "unavailable", "temporarily")
QUOTA_MARKERS = ("429", "quota", "rate limit", "resource_exhausted")
AUTH_MARKERS = ("403", "permission", "api key", "unauthorized", "invalid api key")

st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="wide")
st.title("📈 ICT Reversal AI Detector V3 Fixed")
st.caption("Android-friendly Streamlit dashboard • Gemini vision • ICT assistant")

def get_api_key() -> str:
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

def get_models() -> List[str]:
    raw = ""
    try:
        raw = st.secrets.get("GEMINI_MODELS", "")
    except Exception:
        pass
    if not raw:
        raw = os.getenv("GEMINI_MODELS", "")
    models = [x.strip() for x in str(raw).split(",") if x.strip()] if raw else DEFAULT_MODELS[:]
    # Keep unique order; user can override with model IDs available to their API key.
    return list(dict.fromkeys(models))

def image_to_part(uploaded):
    img = Image.open(uploaded).convert("RGB")
    img.thumbnail((1800, 1800))
    return img

def extract_json(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.I).replace("```", "").strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(cleaned[start:end+1])
        except Exception:
            pass
    return {"raw_analysis": text}

def call_gemini(prompt: str, images: List[Any], models: List[str]) -> Tuple[str, str, List[str]]:
    key = get_api_key()
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY. Add it in Streamlit Secrets.")
    genai.configure(api_key=key)
    failures = []
    for model_name in models:
        for attempt in range(2):
            try:
                model = genai.GenerativeModel(model_name)
                response = model.generate_content([prompt] + images, generation_config={"temperature": 0.15})
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError("The model returned an empty response.")
                return text, model_name, failures
            except Exception as exc:
                msg = str(exc)
                failures.append(f"{model_name} attempt {attempt+1}: {msg[:260]}")
                low = msg.lower()
                # Retry temporary service failures once, then try the next model.
                if any(marker in low for marker in TRANSIENT_MARKERS) and attempt == 0:
                    time.sleep(1.2)
                    continue
                # A 404 commonly means this model ID is unavailable to this API key.
                # Skip it and continue through the configured fallback list.
                if "404" in low or "not found" in low or "model" in low and "does not exist" in low:
                    break
                # Authentication/permission errors affect every model, so stop early.
                if any(marker in low for marker in AUTH_MARKERS):
                    raise RuntimeError(
                        f"Gemini authentication/permission error. Check GEMINI_API_KEY and API access: {msg}"
                    ) from exc
                # Quota limits may be model/project-wide; continue to the next model.
                if any(marker in low for marker in QUOTA_MARKERS):
                    break
                break
    raise RuntimeError("All configured Gemini models failed. " + " | ".join(failures[-4:]))

SYSTEM_ANALYSIS = """
You are an ICT/SMC chart-analysis assistant. Analyze only visible evidence in the supplied chart screenshots.
Never invent prices, candles, timeframe labels, session times, or structures. If unreadable, say unknown.
Return JSON with keys: bias, market_regime, liquidity_draw, liquidity_swept, displacement,
mss_or_choch, fvg, ifvg, order_block, premium_discount, htf_alignment, session_context,
entry_model, invalidation, targets, confidence_0_100, evidence, missing_evidence, verdict.
Use verdict only: A+ SETUP, WATCHLIST, NO TRADE, INSUFFICIENT DATA.
A+ is permitted only when screenshot evidence supports: (1) identifiable liquidity raid,
(2) displacement away from the raid, (3) clear MSS/CHOCH, (4) a usable FVG/IFVG or OB entry zone,
(5) aligned HTF context from a separately supplied H4/Daily screenshot, and
(6) sensible invalidation and liquidity target. If any is absent, do not label A+.
This is educational analysis, not a guarantee or financial advice. State uncertainty.
"""

def build_analysis_prompt(symbol, session, notes, has_htf):
    return f"""{SYSTEM_ANALYSIS}
Symbol: {symbol or 'not specified'}
Trading session: {session}
User notes: {notes or 'none'}
A separate HTF screenshot is {'provided' if has_htf else 'NOT provided'}.
If no HTF screenshot is provided, htf_alignment must be 'unverified' and verdict cannot be A+ SETUP.
Return concise structured JSON, followed by a short human-readable explanation.
"""

def evaluate_gate(data: Dict[str, Any], has_htf: bool) -> Tuple[bool, List[str]]:
    required = [
        ("liquidity raid", "liquidity_swept"),
        ("displacement", "displacement"),
        ("MSS/CHOCH", "mss_or_choch"),
        ("FVG/IFVG/OB entry zone", "fvg"),
    ]
    missing = []
    def meaningful(v):
        if v is None: return False
        s = str(v).strip().lower()
        return s not in ("", "no", "none", "unknown", "not visible", "false", "unverified", "not confirmed")
    for label, key in required:
        val = data.get(key)
        if key == "fvg":
            val = val or data.get("ifvg") or data.get("order_block")
        if not meaningful(val):
            missing.append(label)
    if not has_htf or not meaningful(data.get("htf_alignment")):
        missing.append("verified H4/Daily alignment")
    if not meaningful(data.get("invalidation")):
        missing.append("defined invalidation")
    if not meaningful(data.get("targets")):
        missing.append("liquidity target")
    return len(missing) == 0, missing

def render_report(data, model, failures, has_htf):
    ok, missing = evaluate_gate(data, has_htf)
    declared = data.get("verdict", "INSUFFICIENT DATA")
    verdict = "A+ SETUP" if ok and declared == "A+ SETUP" else (
        "WATCHLIST" if declared in ("A+ SETUP", "WATCHLIST") else declared
    )
    st.subheader("Analysis result")
    st.metric("Verdict", verdict)
    st.caption(f"Model: {model} • {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if missing:
        st.warning("A+ gate blocked. Missing or unverified: " + ", ".join(missing))
    cols = st.columns(3)
    cols[0].metric("Bias", str(data.get("bias", "Unknown")))
    cols[1].metric("Confidence", str(data.get("confidence_0_100", "—")) + "%")
    cols[2].metric("HTF", str(data.get("htf_alignment", "Unverified")))
    fields = [
        ("Market regime", "market_regime"), ("Liquidity draw", "liquidity_draw"),
        ("Liquidity swept", "liquidity_swept"), ("Displacement", "displacement"),
        ("MSS / CHOCH", "mss_or_choch"), ("FVG", "fvg"), ("IFVG", "ifvg"),
        ("Order block", "order_block"), ("Premium / discount", "premium_discount"),
        ("Session context", "session_context"), ("Entry model", "entry_model"),
        ("Invalidation", "invalidation"), ("Targets", "targets"),
    ]
    for label, key in fields:
        value = data.get(key, "Not identified")
        st.write(f"**{label}:** {value}")
    with st.expander("Evidence and missing evidence", expanded=True):
        st.write("**Evidence**")
        st.write(data.get("evidence", "No explicit evidence returned."))
        st.write("**Missing evidence**")
        st.write(data.get("missing_evidence", missing))
    with st.expander("Raw model output"):
        st.json(data)
    if failures:
        with st.expander("Model fallback log"):
            for f in failures:
                st.write("- " + f)

with st.sidebar:
    st.header("Settings")
    symbol = st.text_input("Instrument", "EURUSD")
    session = st.selectbox("Session", ["London", "New York AM", "New York PM", "Asia", "Other"])
    notes = st.text_area("Context / dealing range / news notes", height=90)
    st.caption("Configure GEMINI_API_KEY in Streamlit Secrets.")
    st.caption("Model order can be overridden with GEMINI_MODELS (comma-separated). The app skips unavailable model IDs.")

tab_analyze, tab_agent, tab_checklist, tab_help = st.tabs(["Chart Analyzer", "ICT AI Agent", "A+ Checklist", "Setup"])

with tab_analyze:
    st.subheader("Upload chart screenshots")
    c1, c2 = st.columns(2)
    with c1:
        ltf_file = st.file_uploader("Entry timeframe screenshot (M1/M5/M15)", type=["png","jpg","jpeg"], key="ltf")
        htf_file = st.file_uploader("Higher timeframe screenshot (H4 or Daily)", type=["png","jpg","jpeg"], key="htf")
    with c2:
        mid_file = st.file_uploader("Optional context screenshot (M15/H1)", type=["png","jpg","jpeg"], key="mid")
        st.info("For a valid A+ gate, upload a separate H4 or Daily screenshot. No HTF image = no A+ verdict.")
    if ltf_file:
        st.image(ltf_file, caption="Entry timeframe", use_container_width=True)
    if htf_file:
        st.image(htf_file, caption="HTF context", use_container_width=True)
    if mid_file:
        st.image(mid_file, caption="Context timeframe", use_container_width=True)
    if st.button("Analyze ICT setup", type="primary", use_container_width=True):
        if not ltf_file:
            st.error("Upload an entry timeframe screenshot first.")
        else:
            try:
                images = [image_to_part(ltf_file)]
                if mid_file: images.append(image_to_part(mid_file))
                if htf_file: images.append(image_to_part(htf_file))
                prompt = build_analysis_prompt(symbol, session, notes, bool(htf_file))
                with st.spinner("Analyzing chart evidence..."):
                    raw, used, failures = call_gemini(prompt, images, get_models())
                data = extract_json(raw)
                st.session_state["last_report"] = {"data": data, "raw": raw, "model": used, "failures": failures, "has_htf": bool(htf_file)}
                render_report(data, used, failures, bool(htf_file))
            except Exception as e:
                st.error(str(e))
    if st.session_state.get("last_report") and not st.button("Show last report"):
        pass
    elif st.session_state.get("last_report"):
        r = st.session_state["last_report"]
        render_report(r["data"], r["model"], r["failures"], r["has_htf"])

with tab_agent:
    st.subheader("Ask the ICT assistant")
    st.caption("Ask about the current report, ICT concepts, trade validation, or why a setup failed the A+ gate.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    question = st.chat_input("Ask an ICT trading question...")
    if question:
        st.session_state.chat_history.append({"role":"user","content":question})
        with st.chat_message("user"):
            st.markdown(question)
        report = st.session_state.get("last_report")
        context = json.dumps(report["data"], ensure_ascii=False)[:7000] if report else "No chart report available."
        history = "\n".join(f'{x["role"]}: {x["content"]}' for x in st.session_state.chat_history[-8:])
        agent_prompt = f"""You are a careful ICT trading education assistant. Explain concepts clearly, distinguish facts from hypotheses,
never fabricate chart values, never promise win rates, and never tell the user a trade is guaranteed.
For setup approval, apply the same strict A+ gate: liquidity raid, displacement, MSS/CHOCH, FVG/IFVG/OB,
separate verified H4/Daily alignment, invalidation and target. If evidence is missing say so.
Current chart report: {context}
Conversation:
{history}
Answer the latest user question with practical, concise detail."""
        try:
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer, used, failures = call_gemini(agent_prompt, [], get_models())
                    st.markdown(answer)
                    st.caption(f"Model: {used}")
                    if failures:
                        st.caption(f"Fallback attempts: {len(failures)}")
            st.session_state.chat_history.append({"role":"assistant","content":answer})
        except Exception as e:
            st.error(str(e))
    if st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()

with tab_checklist:
    st.subheader("Manual ICT A+ reversal checklist")
    st.caption("Use this as an evidence checklist; a checked box is your confirmation, not automated proof.")
    checks = [
        "HTF draw on liquidity is clear (H4/Daily)",
        "Price reaches a meaningful external/internal liquidity pool",
        "Liquidity raid / sweep is visible",
        "Strong displacement away from the raid",
        "MSS / CHOCH confirmed with a meaningful swing",
        "FVG / IFVG / OB entry zone is identifiable",
        "Entry is in sensible premium/discount location",
        "Session and timing are appropriate",
        "Invalidation is defined beyond structure",
        "Target is a logical opposing liquidity pool",
        "Risk/reward and event risk are acceptable",
    ]
    completed = 0
    for item in checks:
        if st.checkbox(item, key="check_"+str(checks.index(item))):
            completed += 1
    st.progress(completed / len(checks))
    st.write(f"Checklist: **{completed}/{len(checks)}**")
    if completed == len(checks):
        st.success("All manual checks marked. This is not a guarantee; verify chart evidence and risk.")
    else:
        st.warning("Incomplete checklist. Wait or gather more evidence rather than forcing a trade.")

with tab_help:
    st.subheader("Android / Streamlit deployment")
    st.markdown("""
1. Extract this ZIP on a computer or upload the files to a GitHub repository.
2. Create a Streamlit Community Cloud app using `app.py` as the entry point.
3. In Streamlit app settings → Secrets, add:
```toml
GEMINI_API_KEY = "YOUR_GOOGLE_AI_STUDIO_API_KEY"
# Optional: comma-separated model IDs available to your key
GEMINI_MODELS = "gemini-3.5-flash-lite,gemini-2.5-flash-lite,gemini-2.0-flash-lite"
```
4. Deploy, then open the Streamlit URL in Android Chrome and choose Add to Home screen.
5. If a model ID is unavailable for your API key/region, replace it in `GEMINI_MODELS`.
""")
    st.warning("Free-tier limits, supported model IDs and availability vary by account and region. A fallback model is not guaranteed to have free quota.")
    st.markdown("**Important limitations:** chart interpretation is vision-model-assisted, not tick-accurate computer vision. Validate all levels manually. This app does not place trades or connect to a broker.")
