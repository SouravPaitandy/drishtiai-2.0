import streamlit as st
from PIL import Image
from services.enhancement_service import run_enhancement
from services.detection_service import run_detection
from services.model_manager import METHOD_MAP

st.title("🔍 Object Detection")
st.write("Run YOLO detection on an enhanced image.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    pil_img = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(pil_img, caption="Original Image", use_column_width=True)
        
    method = st.selectbox("Select Enhancement Method before Detection", options=list(METHOD_MAP.keys()))
    
    if st.button("Run Detection"):
        with st.spinner("Enhancing..."):
            enhanced_img, enh_ms = run_enhancement(pil_img, method)
            
        with st.spinner("Detecting..."):
            det_count, avg_conf, det_ms, drawn_img = run_detection(enhanced_img)
            
        with col2:
            st.image(drawn_img, caption=f"Detection on {method} (Count: {det_count}, Conf: {avg_conf:.2f})", use_column_width=True)
            
        st.success(f"Enhancement: {enh_ms:.2f} ms | Detection: {det_ms:.2f} ms | Total: {enh_ms + det_ms:.2f} ms")
