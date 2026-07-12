import time
import torch
from PIL import Image
from .model_manager import get_enhancement_model, get_device

def run_enhancement(pil_image: Image.Image, method_name: str) -> tuple[Image.Image, float]:
    """Runs enhancement and returns the enhanced PIL image and inference time (ms)."""
    device = get_device()
    model = get_enhancement_model(method_name)
    
    # Preprocess
    tensor = model.preprocess(pil_image, device)
    
    # Enhance
    t0_enh = time.perf_counter()
    with torch.no_grad():
        out_tensor = model(tensor)
    ms = (time.perf_counter() - t0_enh) * 1000.0
    
    # Postprocess
    enhanced_pil = model.postprocess(out_tensor)
    
    return enhanced_pil, ms
