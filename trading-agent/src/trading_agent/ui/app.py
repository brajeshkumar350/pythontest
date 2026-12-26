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

st.set_page_config(page_title="India Trading Agent", layout="wide")
st.title("India Trading Agent")
st.caption("Agent: LangGraph + Groq | Market: NSE endpoints | Search: Tavily | Memory: Qdrant")

st.warning("Paper/research mode only. No live brokerage integration is enabled.")

with st.sidebar:
    st.header("Agent stack")
    st.write("Orchestration: LangGraph")
    st.write("LLM: Groq")
    st.write("Web: Tavily")
    st.write("Vector: Qdrant")
    symbol = st.text_input("NSE symbol", "RELIANCE").upper()
    run = st.button("Analyze")

if run:
    with st.spinner("Running supervised analysis..."):
        result = build_workflow().invoke({"symbol": symbol})
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Market snapshot")
        st.json(result.get("snapshot", {}))
        st.subheader("Web research")
        st.json(result.get("research", []))
    with col2:
        st.subheader("Decision")
        st.json(result.get("decision", {}))
        st.subheader("LLM analysis")
        st.write(result.get("analysis", ""))
