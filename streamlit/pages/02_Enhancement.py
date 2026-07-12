import streamlit as st
from PIL import Image
from services.enhancement_service import run_enhancement
from services.model_manager import METHOD_MAP

st.title("✨ Image Enhancement")
st.write("Upload a foggy image and choose a method to enhance it.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
if uploaded_file:
    pil_img = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(pil_img, caption="Original Image", use_column_width=True)
    
    method = st.selectbox("Select Enhancement Method", options=list(METHOD_MAP.keys()))
    
    if st.button("Enhance"):
        with st.spinner(f"Running {method}..."):
            enhanced_img, ms = run_enhancement(pil_img, method)
            
        with col2:
            st.image(enhanced_img, caption=f"Enhanced ({method})", use_column_width=True)
        st.success(f"Enhancement completed in {ms:.2f} ms")
