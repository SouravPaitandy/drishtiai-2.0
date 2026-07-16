import streamlit as st
import pandas as pd
from pathlib import Path
import os

st.title("📊 Research Results & Analysis")
st.markdown("Comprehensive performance metrics and evaluation outcomes for **DrishtiEnhance V1**.")

st.markdown("---")

st.markdown("### 1. Final Performance Dashboard")
st.markdown("The dashboard below visualizes the performance of DrishtiEnhance compared to leading state-of-the-art architectures (FFA-Net, DehazeFormer) on the FoggyDriving dataset using YOLOv8 object detection.")

dashboard_path = Path("analysis/figures/final_research_dashboard.png")
if dashboard_path.exists():
    st.image(str(dashboard_path), use_container_width=True)
else:
    st.error(f"Dashboard image not found at {dashboard_path}. Please run the analysis scripts first.")

st.markdown("---")

st.markdown("### 2. Statistical Findings & Conclusions")

st.info("""
#### Conclusion 1: Edge-Optimized Competitiveness
DrishtiEnhance V1 successfully restored visibility and achieved competitive object detection counts (Mean: 4.68 detections/image) while utilizing a fraction of the computational overhead compared to heavy-weight Transformer (DehazeFormer) and Feature Fusion (FFA-Net) architectures.
""")

st.info("""
#### Conclusion 2: Significance vs. Baseline
While DrishtiEnhance resulted in an absolute increase in mean detections over the original degraded images (+0.0297 mean difference), the paired statistical testing (p=0.366) indicates that this specific improvement margin did not meet the strict 95% confidence threshold for statistical significance on this particular dataset slice.
""")

st.info("""
#### Conclusion 3: Architecture Trade-offs
Although larger models like DehazeFormer demonstrated statistically significant advantages in sheer detection recovery (p=0.003), their high latency prohibits real-time application in autonomous driving. DrishtiEnhance represents a foundational step toward balancing real-time edge processing constraints with effective dehazing capabilities.
""")
