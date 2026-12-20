"""Serve the browser-only expression classifier through Streamlit."""

from pathlib import Path
import sys

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.config import DEFAULT_MIN_CONFIDENCE, DEFAULT_SMOOTHING_ALPHA, EMOTIONS

st.set_page_config(page_title="Facial Emotion Detection", page_icon="📷", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer {max-width: 1100px; padding-top: 3.4rem; padding-bottom: 2rem;}
</style>
""", unsafe_allow_html=True)
viewer = components.declare_component("expression_viewer", path=str(HERE / "component"))
viewer(labels=EMOTIONS, threshold=DEFAULT_MIN_CONFIDENCE,
       alpha=DEFAULT_SMOOTHING_ALPHA, key="viewer")
