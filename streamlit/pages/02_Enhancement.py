import streamlit as st
from PIL import Image
from services.enhancement_service import run_enhancement

st.title("✨ Image Enhancement")
st.markdown("Upload a degraded or hazy image to restore visibility using **DrishtiEnhance V1**.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"], help="Select a foggy/hazy image for enhancement.")

if uploaded_file:
    try:
        pil_img = Image.open(uploaded_file).convert("RGB")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original (Degraded)")
            st.image(pil_img, use_container_width=True)
            
            if st.button("Run Enhancement", type="primary"):
                with st.spinner("Processing image with DrishtiEnhance V1..."):
                    enhanced_img, ms = run_enhancement(pil_img, "DrishtiEnhance")
                    
                with col2:
                    st.markdown("#### Enhanced (DrishtiEnhance)")
                    st.image(enhanced_img, use_container_width=True)
                    st.success(f"Inference completed in **{ms:.2f} ms**")
                    
    except Exception as e:
        st.error(f"Failed to process image. Please upload a valid image file. Error: {str(e)}")
