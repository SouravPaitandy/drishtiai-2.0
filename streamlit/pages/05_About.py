import streamlit as st

st.title("ℹ️ About DrishtiAI 2.0")

st.markdown("""
### Architecture

DrishtiAI 2.0 features a completely decoupled architecture separating the frontend Streamlit application from the core deep learning backend.

- **Backend Evaluator**: Preprocesses and loads models like `AOD-Net`, `FFA-Net`, `DehazeFormer`, and `DrishtiEnhance`.
- **YOLO Wrapper**: Interfaces smoothly with `ultralytics YOLOv8` while completely staying within Python APIs (no CLI calls).
- **Streamlit Frontend**: Only handles UI, calling out to caching services (`model_manager.py`) so models are kept loaded in memory.

### Models
1. **Original**: Pass-through baseline.
2. **AOD-Net**: Lightweight CNN.
3. **FFA-Net**: Feature Fusion Attention Network (heavyweight).
4. **DehazeFormer**: Transformer-based model.
5. **DrishtiEnhance**: Our custom, lightweight framework for real-time edge processing.

**Version:** 2.0.0
""")
