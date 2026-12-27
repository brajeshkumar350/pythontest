import sys
import os
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

# Streamlit Community Cloud secrets are not automatically exposed as environment variables.
try:
    for key, value in st.secrets.items():
        if isinstance(value, (str, int, float)):
            os.environ[key.upper()] = str(value)
except Exception:
    pass

from trading_agent.graph.workflow import build_workflow
from trading_agent.data.symbol_search import search_symbols
from trading_agent.alerts.sms import news_fingerprint, send_news_sms

st.set_page_config(page_title="India Trading Agent", page_icon="IN", layout="centered")

st.markdown(
    """
    <style>
    .block-container {max-width: 980px; padding-top: 2rem;}
    [data-testid="stMetric"] {background: #f7f9fc; border: 1px solid #e6eaf0; border-radius: 10px; padding: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("India Trading Agent")
st.caption("LangGraph orchestration · Groq analysis · NSE MCP market data")

search_col, find_col = st.columns([3, 1], vertical_alignment="bottom")
with search_col:
    search_text = st.text_input("Search share name or symbol", "Reliance").strip()
with find_col:
    find = st.button("Find", use_container_width=True)

if "symbol_matches" not in st.session_state:
    st.session_state.symbol_matches = []

if find:
    with st.spinner("Finding similar shares..."):
        st.session_state.symbol_matches = search_symbols(search_text)

if st.session_state.symbol_matches:
    labels = [
        f"{match['symbol']} — {match['name']} ({match['score']:.0%})"
        for match in st.session_state.symbol_matches
    ]
    selected = st.selectbox("Closest matches", labels)
    symbol = selected.split(" — ", 1)[0]
else:
    symbol = search_text.upper()

run = st.button("Analyze", type="primary", use_container_width=True)
send_news_alert = st.checkbox(
    "Send SMS if share news is found",
    value=False,
    help="Requires configured Twilio credentials. SMS delivery may be charged.",
)

st.caption("Paper/research mode only · no real orders")

if run:
    if not symbol:
        st.warning("Enter an NSE symbol.")
    else:
        with st.spinner("Analyzing..."):
            result = build_workflow().invoke({"symbol": symbol})

        decision = result.get("decision", {})
        snapshot = result.get("snapshot", {})
        action = decision.get("action", "HOLD")
        confidence = float(decision.get("confidence", 0))
        price = snapshot.get("last_price")
        change = snapshot.get("change_percent")
        month_change = snapshot.get("30_day_change_pct")
        range_position = snapshot.get("52_week_range_position_pct")
        confidence_label = "Not scored" if confidence <= 0 else f"{confidence:.0%}"

        action_color = {"BUY": "#138a56", "SELL": "#c73e3a", "HOLD": "#5c677d"}[action]
        st.markdown(
            f"""
            <div style="display:flex; gap:8px; align-items:center; margin:12px 0 8px;">
              <span style="font-size:28px; color:{action_color}; font-weight:700;">{action}</span>
              <span style="color:#5c677d;">{symbol}</span>
              <span style="margin-left:auto; color:#5c677d;">{confidence_label} confidence</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Decision", action)
        m2.metric("Confidence", confidence_label)
        m3.metric("LTP", "—" if price is None else f"{price:,.2f}")
        m4.metric("Change", "—" if change is None else f"{change:+.2f}%")
        m5.metric("Mode", "Paper")

        rationale = decision.get("rationale", "No rationale was returned.")
        st.write(rationale)

        p1, p2 = st.columns(2)
        with p1:
            st.subheader("30-day performance")
            if month_change is None:
                st.caption("Not provided by the market source.")
            else:
                st.metric("30-day change", f"{float(month_change):+.2f}%")
                st.progress(min(1.0, max(0.0, (float(month_change) + 20) / 40)))
        with p2:
            st.subheader("52-week position")
            if range_position is None:
                st.caption("Not provided by the market source.")
            else:
                st.metric("Range position", f"{float(range_position):.0f}%")
                st.progress(min(1.0, max(0.0, float(range_position) / 100)))

        st.subheader("Latest share news")
        news = result.get("research", [])
        usable_news = [item for item in news if item.get("title") and item.get("title") != "Research disabled"]
        if not usable_news:
            st.caption("No share-specific news returned.")
        else:
            for item in usable_news[:3]:
                title = item.get("title", "Untitled")
                content = item.get("content", "")
                url = item.get("url", "")
                if url:
                    st.markdown(f"- [{title}]({url})")
                else:
                    st.markdown(f"- {title}")
                if content:
                    st.caption(content[:220])

        if send_news_alert and usable_news:
            fingerprint = news_fingerprint(symbol, usable_news)
            alerted_key = f"news_alerted_{symbol}"
            if st.session_state.get(alerted_key) != fingerprint:
                sms_result = send_news_sms(symbol, usable_news)
                if sms_result.get("sent"):
                    st.session_state[alerted_key] = fingerprint
                    st.success("SMS news alert sent.")
                else:
                    st.warning(f"SMS alert not sent: {sms_result.get('reason', 'Unknown reason')}")

        with st.expander("Data source"):
            st.caption(snapshot.get("source", "Unknown"))
