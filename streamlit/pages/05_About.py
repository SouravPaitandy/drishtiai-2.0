import streamlit as st

st.title("ℹ️ About DrishtiAI 2.0")
st.markdown("### Research & Architecture Overview")

st.markdown("---")

st.markdown("""
**DrishtiAI 2.0** is an academic research project focused on building computationally efficient, edge-deployable image enhancement algorithms that improve the reliability of autonomous systems operating in degraded visual environments (e.g., fog, haze, smoke).

### The DrishtiEnhance V1 Architecture
The core contribution of this project is the **DrishtiEnhance V1** architecture. Designed from the ground up for low-latency inference, the model completely avoids heavy-weight self-attention mechanisms and dense feature-fusion blocks. 

Instead, it utilizes a streamlined residual-learning CNN topology tailored to correct the specific atmospheric scattering paradigms that cause YOLO object detectors to fail.

#### Key Characteristics:
- **Parameter Efficient:** Requires only a fraction of the parameters compared to Transformer-based dehazing models.
- **Edge-Optimized:** Designed for rapid inference on constrained hardware (e.g., edge TPUs, mobile GPUs).
- **Task-Driven:** Trained to specifically recover features critical for downstream computer vision tasks, rather than optimizing purely for human-perceptual metrics (PSNR/SSIM).

### The Pipeline
This demonstration interface wraps the core deep learning backend in a clean, decoupled architecture:
1. **Enhancement Engine:** Executes the trained DrishtiEnhance model checkpoint to restore degraded inputs.
2. **Detection Engine:** Immediately routes the restored image through `ultralytics YOLOv8` to quantify the real-world impact of the enhancement.

---
### 👥 Research Team
- **Sourav Paitandy** *(Lead Researcher & Developer)*
- **Abhijit Kumar Majee**
- **Sumit Kumar**
- **Supratip Roy**

**Project Guide:**
- **Mr. Rahul Shyam** - Assistant Professor, Dept. of Computer Science and Engineering, NSHM Knowledge Campus, Durgapur

---
**DrishtiAI 2.0 Research Demonstration**  
*Version: 2.0.0 (Release)*
""")
