import streamlit as st
import torch
from pathlib import Path
import sys

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluator import DrishtiEnhanceMethod
from integration.yolo_wrapper import load_model as load_yolo

METHOD_MAP = {
    "DrishtiEnhance": DrishtiEnhanceMethod,
}

@st.cache_resource
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource(show_spinner=False)
def get_enhancement_model(method_name: str):
    """Loads and caches the requested enhancement method."""
    if method_name not in METHOD_MAP:
        raise ValueError(f"Unknown method {method_name}")
    
    model = METHOD_MAP[method_name]()
    
    if method_name == "DrishtiEnhance":
        weights_path = PROJECT_ROOT / "checkpoints" / "drishtienhance" / "best.pt"
        if weights_path.exists():
            checkpoint = torch.load(weights_path, map_location=get_device())
            if 'model_state_dict' in checkpoint:
                model.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.model.load_state_dict(checkpoint)
                
    return model

@st.cache_resource(show_spinner=False)
def get_yolo_model():
    """Loads and caches YOLOv8n."""
    device = get_device()
    model = load_yolo(device=str(device))
    return model
