import time
import torch
from PIL import Image
from .model_manager import get_enhancement_model, get_device

def run_enhancement(pil_image: Image.Image, method_name: str) -> tuple[Image.Image, float]:
    """Runs enhancement and returns the enhanced PIL image and inference time (ms)."""
    device = get_device()
    model = get_enhancement_model(method_name)
    
    import numpy as np
    
    # Preprocess: PIL -> numpy -> tensor
    arr = np.array(pil_image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Enhance
    t0_enh = time.perf_counter()
    with torch.no_grad():
        out_tensor = model(tensor)
    ms = (time.perf_counter() - t0_enh) * 1000.0
    
    # Postprocess: tensor -> numpy -> PIL
    out_arr = out_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    out_arr = (out_arr * 255.0).clip(0, 255).astype(np.uint8)
    enhanced_pil = Image.fromarray(out_arr)
    
    return enhanced_pil, ms
