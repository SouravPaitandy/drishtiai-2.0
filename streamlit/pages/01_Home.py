import streamlit as st

st.title("👁️ DrishtiAI 2.0")
st.markdown("### A Lightweight Edge-AI Framework for Object Detection in Degraded Visual Environments")

st.markdown("---")

st.markdown("""
Welcome to the official research demonstration for **DrishtiAI 2.0**.

This application demonstrates our novel, lightweight image enhancement framework, **DrishtiEnhance V1**, which is specifically designed to restore visibility in foggy driving conditions while operating efficiently on edge devices.

Unlike traditional image restoration techniques that focus purely on human visual perception (e.g., PSNR/SSIM), DrishtiEnhance is optimized specifically as a pre-processing stage for downstream computer vision tasks—specifically, **YOLOv8 Object Detection**.

### 🔬 Demonstration Capabilities

Use the sidebar to explore the research outcomes:

- **✨ Image Enhancement**: Upload any hazy or foggy image to visually evaluate the real-time dehazing capabilities of DrishtiEnhance.
- **🔍 Object Detection**: Observe how DrishtiEnhance improves the detection of vehicles, pedestrians, and infrastructure in severely degraded environments.
- **📊 Research Results**: Review our aggregate performance metrics, statistical significance testing, and final research conclusions based on our evaluation dataset.
- **ℹ️ About**: Learn more about the underlying architecture and the design philosophy of the framework.

---
*This interface is designed for academic review and demonstration purposes. All processing utilizes the final, converged `DrishtiEnhance V1` checkpoint.*
""")
