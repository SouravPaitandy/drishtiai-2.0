import streamlit as st
from PIL import Image
from services.enhancement_service import run_enhancement
from services.detection_service import run_detection

st.title("🔍 Object Detection")
st.markdown("Run YOLOv8 object detection sequentially after real-time enhancement by **DrishtiEnhance V1**.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"], help="Select a foggy/hazy image for detection.")

if uploaded_file:
    try:
        pil_img = Image.open(uploaded_file).convert("RGB")
        
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original (Degraded)")
            st.image(pil_img, use_container_width=True)
            
            if st.button("Run Pipeline (Enhance → Detect)", type="primary"):
                with st.spinner("Enhancing image with DrishtiEnhance..."):
                    enhanced_img, enh_ms = run_enhancement(pil_img, "DrishtiEnhance")
                    
                with st.spinner("Running YOLOv8 detection..."):
                    det_count, avg_conf, det_ms, drawn_img = run_detection(enhanced_img)
                    
                with col2:
                    st.markdown(f"#### Detection Results")
                    st.image(drawn_img, use_container_width=True)
                    
                    st.info(f"**Objects Detected:** {det_count} &nbsp;&nbsp;|&nbsp;&nbsp; **Avg Confidence:** {avg_conf:.2f}")
                    st.success(f"**Pipeline Latency:** Enhancement ({enh_ms:.2f} ms) + Detection ({det_ms:.2f} ms) = **{enh_ms + det_ms:.2f} ms**")

    except Exception as e:
        st.error(f"Failed to process image. Please upload a valid image file. Error: {str(e)}")
