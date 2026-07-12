import streamlit as st
import pandas as pd
from PIL import Image
from services.enhancement_service import run_enhancement
from services.detection_service import run_detection
from services.model_manager import METHOD_MAP

st.title("📊 Model Comparison")
st.write("Compare all models side-by-side with metrics.")

uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file:
    pil_img = Image.open(uploaded_file).convert("RGB")
    st.image(pil_img, caption="Original Image", use_column_width=True)
    
    if st.button("Run Full Comparison"):
        results_data = []
        
        # We will create tabs for each model so the user can see the images
        tabs = st.tabs(list(METHOD_MAP.keys()))
        
        # We need a progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for idx, (method, _Tab) in enumerate(zip(METHOD_MAP.keys(), tabs)):
            status_text.text(f"Processing {method}...")
            
            with _Tab:
                st.subheader(f"{method}")
                
                with st.spinner(f"Enhancing with {method}..."):
                    enhanced_img, enh_ms = run_enhancement(pil_img, method)
                
                with st.spinner(f"Detecting on {method}..."):
                    det_count, avg_conf, det_ms, drawn_img = run_detection(enhanced_img)
                
                total_ms = enh_ms + det_ms
                
                # Show results in columns
                col1, col2 = st.columns(2)
                with col1:
                    st.image(enhanced_img, caption="Enhanced Image", use_column_width=True)
                with col2:
                    st.image(drawn_img, caption="Detection Output", use_column_width=True)
                    
                st.write(f"**Enhancement Time:** {enh_ms:.2f} ms")
                st.write(f"**Detection Time:** {det_ms:.2f} ms")
                st.write(f"**Total Time:** {total_ms:.2f} ms")
                st.write(f"**Objects Detected:** {det_count}")
                st.write(f"**Average Confidence:** {avg_conf:.2f}")
                
                # Append to dataframe
                results_data.append({
                    "Method": method,
                    "Objects Detected": det_count,
                    "Avg Confidence": round(avg_conf, 2),
                    "Enhancement Time (ms)": round(enh_ms, 2),
                    "Detection Time (ms)": round(det_ms, 2),
                    "Total Time (ms)": round(total_ms, 2)
                })
                
            progress_bar.progress((idx + 1) / len(METHOD_MAP))
            
        status_text.text("Comparison complete!")
        
        st.subheader("Summary Metrics")
        df = pd.DataFrame(results_data)
        st.dataframe(df, use_container_width=True)
