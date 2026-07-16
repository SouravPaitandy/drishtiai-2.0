"""
integration/yolo_wrapper.py
============================
Clean Python wrapper around the Ultralytics YOLOv8 model.
Project : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)

Purpose
-------
Provides a thin, well-documented abstraction over Ultralytics YOLO so that
the rest of the codebase (trainer, Streamlit, pipeline) never has to interact
with the raw Ultralytics API directly. This isolates the dependency and makes
swapping to a different YOLO version trivial — only this file needs to change.

Design Decisions
----------------
- Tensor input : predict() accepts a (1, 3, H, W) float32 PyTorch tensor
  in [0, 1] and converts it internally to the uint8 NumPy format that
  Ultralytics expects. Callers never need to know about this conversion.
- No CLI       : all interaction happens through the Python API.
- No training  : this wrapper is inference- and inspection-only.
- No image I/O : no images are read from or written to disk.
- Raw results  : predict() returns the native Ultralytics Results list so
  callers can access boxes, masks, keypoints, etc. without any loss of
  information.

Usage
-----
    from integration.yolo_wrapper import load_model, predict, freeze, unfreeze

    model = load_model()                    # loads YOLOv8n
    results = predict(model, tensor)        # tensor: (1, 3, H, W) in [0, 1]
    freeze(model, n=10)                     # freeze first 10 layers
    unfreeze(model)                         # restore all layers to trainable
"""

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log = logging.getLogger("YOLOWrapper")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "yolov8n.pt"    # nano — smallest, fastest YOLOv8 variant
DEFAULT_CONF  = 0.25            # default confidence threshold for predictions
DEFAULT_IOU   = 0.45            # default IoU threshold for NMS


# ===========================================================================
# Core API
# ===========================================================================

def load_model(
    model_name: str = DEFAULT_MODEL,
    device    : str | None = None,
) -> YOLO:
    """
    Load a YOLOv8 model from Ultralytics.

    If the model weights are not found locally, Ultralytics will automatically
    download them from the official source. Subsequent calls use the cached
    weights.

    Parameters
    ----------
    model_name : str
        Model identifier accepted by Ultralytics, e.g. 'yolov8n.pt',
        'yolov8s.pt', 'yolov8m.pt'. Default is 'yolov8n.pt' (nano).
    device : str | None
        Compute device, e.g. 'cpu', 'cuda', 'cuda:0'. If None, Ultralytics
        picks the best available device automatically.

    Returns
    -------
    YOLO
        Loaded Ultralytics YOLO model instance.

    Examples
    --------
    >>> model = load_model()                    # YOLOv8n, auto device
    >>> model = load_model("yolov8s.pt", "cpu") # YOLOv8s, force CPU
    """
    log.info("Loading YOLO model: %s  |  device: %s", model_name, device or "auto")
    model = YOLO(model_name)

    if device is not None:
        model.to(device)

    log.info("YOLO model loaded — %s", model_name)
    return model


def predict(
    model     : YOLO,
    tensor    : torch.Tensor,
    conf      : float = DEFAULT_CONF,
    iou       : float = DEFAULT_IOU,
    verbose   : bool  = False,
) -> list[Any]:
    """
    Run YOLO inference on a PyTorch tensor.

    Internally converts the (1, 3, H, W) float32 tensor in [0.0, 1.0] to a
    (H, W, 3) uint8 NumPy array in [0, 255] — the format Ultralytics expects
    when receiving an in-memory image.

    Parameters
    ----------
    model : YOLO
        Loaded YOLO model returned by load_model().
    tensor : torch.Tensor
        Input image tensor of shape (1, 3, H, W), dtype float32, values in
        [0.0, 1.0]. Exactly one image per call (batch size must be 1).
    conf : float
        Minimum confidence threshold. Detections below this value are
        discarded. Default 0.25.
    iou : float
        IoU threshold used for Non-Maximum Suppression. Default 0.45.
    verbose : bool
        If False (default), suppresses Ultralytics console output.

    Returns
    -------
    list[ultralytics.engine.results.Results]
        Raw Ultralytics Results list. Each element exposes:
          .boxes   → detected bounding boxes, confidence scores, class IDs
          .masks   → segmentation masks (if applicable)
          .names   → class name mapping dict
          .orig_img → the input image as NumPy uint8

    Raises
    ------
    ValueError
        If tensor does not have shape (1, 3, H, W).

    Examples
    --------
    >>> results = predict(model, tensor)
    >>> for box in results[0].boxes:
    ...     print(box.xyxy, box.conf, box.cls)
    """
    if tensor.dim() != 4 or tensor.shape[0] != 1 or tensor.shape[1] != 3:
        raise ValueError(
            f"Expected tensor of shape (1, 3, H, W), got {tuple(tensor.shape)}"
        )

    # Convert: (1, 3, H, W) float [0,1] → (H, W, 3) uint8 [0,255]
    np_image: np.ndarray = (
        tensor.squeeze(0)           # (3, H, W)
              .permute(1, 2, 0)     # (H, W, 3)
              .cpu()
              .float()
              .numpy()
        * 255.0
    ).clip(0, 255).astype(np.uint8)[..., ::-1] # Swap RGB -> BGR for Ultralytics

    results = model.predict(
        source  = np_image,
        conf    = conf,
        iou     = iou,
        verbose = verbose,
        save    = False,            # never write to disk
        save_txt= False,
    )

    log.debug(
        "predict() — %d detection(s) found",
        len(results[0].boxes) if results and results[0].boxes else 0,
    )
    return results


def freeze(model: YOLO, n: int | None = None) -> None:
    """
    Freeze the first *n* layers of the underlying PyTorch backbone.

    Frozen layers have requires_grad=False on all parameters, so they are
    skipped during backpropagation. This is useful for fine-tuning only the
    head while keeping the pre-trained backbone fixed.

    Parameters
    ----------
    model : YOLO
        Ultralytics YOLO model.
    n : int | None
        Number of layers (from the start of the model) to freeze.
        If None, all layers are frozen.

    Examples
    --------
    >>> freeze(model, n=10)   # freeze first 10 layers
    >>> freeze(model)         # freeze entire model
    """
    torch_model: nn.Module = model.model

    layers = list(torch_model.parameters())
    target = layers if n is None else layers[:n]

    for param in target:
        param.requires_grad = False

    frozen_count = sum(1 for p in torch_model.parameters() if not p.requires_grad)
    log.info("freeze() — %d parameter tensors frozen", frozen_count)


def unfreeze(model: YOLO) -> None:
    """
    Restore all model parameters to trainable (requires_grad=True).

    Call this to undo a previous freeze() call and allow full model
    fine-tuning.

    Parameters
    ----------
    model : YOLO
        Ultralytics YOLO model.

    Examples
    --------
    >>> unfreeze(model)
    """
    torch_model: nn.Module = model.model

    for param in torch_model.parameters():
        param.requires_grad = True

    total = sum(1 for _ in torch_model.parameters())
    log.info("unfreeze() — all %d parameter tensors set to trainable", total)


def train_mode(model: YOLO) -> None:
    """
    Set the underlying PyTorch model to training mode.

    In training mode, dropout and batch normalisation layers behave
    differently than in eval mode. Call this before a custom training loop.

    Parameters
    ----------
    model : YOLO
        Ultralytics YOLO model.

    Examples
    --------
    >>> train_mode(model)
    """
    model.model.train()
    log.info("train_mode() — model set to TRAIN mode")


def eval_mode(model: YOLO) -> None:
    """
    Set the underlying PyTorch model to evaluation mode.

    In eval mode, dropout is disabled and batch normalisation uses running
    statistics. Always call this before running inference.

    Parameters
    ----------
    model : YOLO
        Ultralytics YOLO model.

    Examples
    --------
    >>> eval_mode(model)
    """
    model.model.eval()
    log.info("eval_mode() — model set to EVAL mode")


def get_torch_model(model: YOLO) -> nn.Module:
    """
    Expose the raw underlying PyTorch nn.Module from a YOLO wrapper.

    Useful when you need direct access to model weights, layer inspection,
    or want to pass the backbone into a custom training loop.

    Parameters
    ----------
    model : YOLO
        Ultralytics YOLO model.

    Returns
    -------
    nn.Module
        The raw PyTorch model stored inside the YOLO wrapper.

    Examples
    --------
    >>> torch_model = get_torch_model(model)
    >>> print(type(torch_model))
    """
    return model.model


# ===========================================================================
# Quick sanity check
# ===========================================================================

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    SEPARATOR = "=" * 52

    print()
    print(SEPARATOR)
    print("  YOLO Wrapper — Sanity Check")
    print(SEPARATOR)

    # 1. Load model
    yolo = load_model()
    print(f"  Model type  : {type(yolo)}")

    # 2. Expose PyTorch model
    torch_model = get_torch_model(yolo)
    print(f"  Torch model : {type(torch_model).__name__}")

    # 3. Eval mode
    eval_mode(yolo)

    # 4. Predict on a random 640x640 tensor
    dummy = torch.rand(1, 3, 640, 640)
    results = predict(yolo, dummy, verbose=False)
    print(f"  Results     : {len(results)} result object(s)")
    boxes = results[0].boxes
    print(f"  Detections  : {len(boxes) if boxes is not None else 0}")

    # 5. Freeze / Unfreeze
    freeze(yolo, n=5)
    unfreeze(yolo)

    # 6. Mode switching
    train_mode(yolo)
    eval_mode(yolo)

    print(SEPARATOR)
    print("  ALL CHECKS PASSED")
    print(SEPARATOR)
    print()
