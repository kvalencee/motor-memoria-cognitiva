from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="MMC · Motor de memoria cognitiva", page_icon=":material/hub:", layout="wide"
)

pagina = st.navigation(
    [
        st.Page("app_pages/chat.py", title="Chat con Gemini", icon=":material/forum:"),
        st.Page("app_pages/cerebro.py", title="Cerebro sin LLM", icon=":material/psychology:"),
    ],
    position="top",
)
pagina.run()
