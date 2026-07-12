import time
from PIL import Image
import torch
import numpy as np
from .model_manager import get_yolo_model
from integration.yolo_wrapper import predict

def run_detection(pil_image: Image.Image) -> tuple[int, float, float, np.ndarray]:
    """Runs YOLO and returns (object_count, avg_conf, time_ms, drawn_image_np)."""
    model = get_yolo_model()
    
    # Convert PIL to Tensor (1, 3, H, W) [0, 1] for yolo_wrapper
    arr = np.array(pil_image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    
    t0 = time.perf_counter()
    results = predict(model, tensor)
    ms = (time.perf_counter() - t0) * 1000.0
    
    # Process results
    res = results[0]
    boxes = res.boxes
    det_count = len(boxes) if boxes is not None else 0
    
    if det_count > 0:
        avg_conf = float(boxes.conf.mean().item())
    else:
        avg_conf = 0.0
        
    drawn_img = res.plot()  # numpy array (H, W, 3) BGR usually
    
    # Ultralytics .plot() returns BGR, so convert to RGB for streamlit
    import cv2
    drawn_img_rgb = cv2.cvtColor(drawn_img, cv2.COLOR_BGR2RGB)
    
    return det_count, avg_conf, ms, drawn_img_rgb
