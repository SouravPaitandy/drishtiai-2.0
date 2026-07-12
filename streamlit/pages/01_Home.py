import streamlit as st

st.title("👁️ DrishtiAI 2.0")
st.markdown("### A lightweight AI enhancement framework for object detection under foggy driving conditions.")

st.markdown("""
Welcome to the DrishtiAI 2.0 interface. This tool provides a clean, modular way to explore our image enhancement pipeline and its impact on downstream object detection (YOLOv8).

#### Navigation
- **✨ Enhancement**: Upload a foggy image, select an enhancement method (e.g., AOD-Net, FFA-Net, DehazeFormer, or our custom DrishtiEnhance), and see the visual results side-by-side.
- **🔍 Detection**: Run object detection on enhanced images to see how dehazing improves YOLO's ability to spot vehicles, pedestrians, and obstacles.
- **📊 Comparison**: Compare all enhancement models simultaneously on a single image, complete with metrics like inference time, object count, and average confidence.

Use the sidebar to navigate between pages.
""")
