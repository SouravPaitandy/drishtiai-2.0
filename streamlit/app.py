import streamlit as st

st.set_page_config(
    page_title="DrishtiAI 2.0",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

pages = {
    "Navigation": [
        st.Page("pages/01_Home.py", title="Home", icon="🏠"),
        st.Page("pages/02_Enhancement.py", title="Enhancement", icon="✨"),
        st.Page("pages/03_Detection.py", title="Detection", icon="🔍"),
        st.Page("pages/04_Comparison.py", title="Comparison", icon="📊"),
        st.Page("pages/05_About.py", title="About", icon="ℹ️"),
    ]
}

pg = st.navigation(pages)
pg.run()
