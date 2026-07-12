"""
integration/pipeline.py
========================
TASK 002 — DrishtiEnhance + YOLO Integration Pipeline.
Project : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)

Pipeline
--------
Input Image
  → DrishtiEnhance          Enhance visual clarity
  → YOLO Wrapper            Detect objects in enhanced image
  → Detection Results       Boxes, confidence, class names, timing

Design Decisions
----------------
- Tensors stay in memory     No intermediate images are written unless
                             save_detection() is explicitly called.
- No CLI                     All interaction is through the Python API.
- No Ultralytics source mods The YOLO wrapper is used as-is.
- No duplicated code         Enhancement functions are imported from
                             scripts/run_enhancement.py; detection helpers
                             are imported from integration/yolo_wrapper.py.
- Type-annotated throughout  Consistent with project coding standards.

Usage
-----
    # As a script (acceptance criteria demo):
    python integration/pipeline.py

    # As an importable module:
    from integration.pipeline import run_detection, visualize_detection
"""

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Path setup — project root and scripts/ must both be on sys.path
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR  = _PROJECT_ROOT / "scripts"

for _p in (_PROJECT_ROOT, _SCRIPTS_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

# Re-use enhancement pipeline functions — no code duplication
from run_enhancement import (       # noqa: E402 (path injection above)
    load_model     as load_enhancement_model,
    load_image,
    preprocess,
    enhance,
    postprocess,
)

# Re-use YOLO wrapper — no code duplication
from yolo_wrapper import (          # noqa: E402
    load_model  as load_yolo_model,
    predict,
    eval_mode,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("DrishtiPipeline")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_YOLO      = "yolov8n.pt"
DEFAULT_CONF      = 0.25
DEFAULT_IOU       = 0.45
DEFAULT_BOX_COLOR = (0, 200, 80)    # RGB green for bounding boxes
DEFAULT_TXT_COLOR = (255, 255, 255) # RGB white for label text


# ===========================================================================
# Result container
# ===========================================================================

@dataclass
class DetectionResult:
    """
    Structured container for one pipeline pass result.

    Attributes
    ----------
    boxes : list[list[float]]
        Detected bounding boxes in [x1, y1, x2, y2] pixel format.
    confidences : list[float]
        Per-detection confidence scores in [0, 1].
    class_ids : list[int]
        Per-detection YOLO class indices.
    class_names : list[str]
        Human-readable class label for each detection.
    enhance_ms : float
        Time spent in the DrishtiEnhance forward pass (milliseconds).
    detect_ms : float
        Time spent in the YOLO forward pass (milliseconds).
    total_ms : float
        Combined enhance + detect wall-clock time (milliseconds).
    """
    boxes       : list[list[float]] = field(default_factory=list)
    confidences : list[float]       = field(default_factory=list)
    class_ids   : list[int]         = field(default_factory=list)
    class_names : list[str]         = field(default_factory=list)
    enhance_ms  : float             = 0.0
    detect_ms   : float             = 0.0
    total_ms    : float             = 0.0

    # ------------------------------------------------------------------
    # Derived helpers (read-only)
    # ------------------------------------------------------------------

    @property
    def n_detections(self) -> int:
        """Total number of detected objects."""
        return len(self.boxes)

    @property
    def avg_confidence(self) -> float:
        """Mean confidence across all detections; 0.0 if none."""
        return float(np.mean(self.confidences)) if self.confidences else 0.0


# ===========================================================================
# Core Pipeline Functions
# ===========================================================================

def run_detection(
    enh_model   : Any,
    yolo_model  : Any,
    pil_image   : Image.Image,
    device      : torch.device,
    conf        : float = DEFAULT_CONF,
    iou         : float = DEFAULT_IOU,
) -> tuple[DetectionResult, torch.Tensor, torch.Tensor]:
    """
    Run the complete DrishtiEnhance → YOLO detection pipeline on one image.

    Tensors stay in memory throughout — no disk I/O is performed here.

    Parameters
    ----------
    enh_model : DrishtiEnhance
        Enhancement model returned by load_enhancement_model().
    yolo_model : YOLO
        YOLO model returned by load_yolo_model().
    pil_image : PIL.Image.Image
        Input image in RGB mode.
    device : torch.device
        Compute device (cpu or cuda).
    conf : float
        YOLO confidence threshold. Default 0.25.
    iou : float
        YOLO IoU threshold for NMS. Default 0.45.

    Returns
    -------
    result : DetectionResult
        Dataclass containing boxes, confidences, class names, and timings.
    input_tensor : torch.Tensor
        The raw (pre-enhancement) input tensor — shape (1, 3, H, W).
    output_tensor : torch.Tensor
        The enhanced output tensor — shape (1, 3, H, W).
    """
    # Step 1 — Preprocess raw image to tensor
    input_tensor = preprocess(pil_image, device)

    # Step 2 — DrishtiEnhance forward pass
    output_tensor, enhance_ms = enhance(enh_model, input_tensor)

    # Step 3 — YOLO forward pass on the enhanced tensor
    t0 = time.perf_counter()
    raw_results = predict(yolo_model, output_tensor, conf=conf, iou=iou)
    detect_ms = (time.perf_counter() - t0) * 1000.0

    # Step 4 — Unpack Ultralytics Results into our clean DetectionResult
    result = DetectionResult(
        enhance_ms = enhance_ms,
        detect_ms  = detect_ms,
        total_ms   = enhance_ms + detect_ms,
    )

    if raw_results and raw_results[0].boxes is not None:
        yolo_boxes = raw_results[0].boxes
        names      = raw_results[0].names          # dict {class_id: class_name}

        for box in yolo_boxes:
            xyxy   = box.xyxy[0].cpu().tolist()    # [x1, y1, x2, y2]
            conf_v = float(box.conf[0].cpu())
            cls_id = int(box.cls[0].cpu())

            result.boxes.append(xyxy)
            result.confidences.append(conf_v)
            result.class_ids.append(cls_id)
            result.class_names.append(names.get(cls_id, str(cls_id)))

    log.info(
        "run_detection() — %d object(s) detected  |  enhance %.1f ms  |  detect %.1f ms",
        result.n_detections, enhance_ms, detect_ms,
    )
    return result, input_tensor, output_tensor


def visualize_detection(
    enhanced_pil : Image.Image,
    result       : DetectionResult,
) -> Image.Image:
    """
    Draw YOLO bounding boxes and labels onto the enhanced image.

    Parameters
    ----------
    enhanced_pil : PIL.Image.Image
        The post-enhancement image (output of postprocess()).
    result : DetectionResult
        Detection results from run_detection().

    Returns
    -------
    PIL.Image.Image
        A copy of *enhanced_pil* with bounding boxes and labels drawn.
        The original image is never mutated.
    """
    vis_img = enhanced_pil.copy()
    draw    = ImageDraw.Draw(vis_img)

    # Attempt to load a proportional font; fall back to default if unavailable
    try:
        font = ImageFont.truetype("arial.ttf", size=14)
    except (OSError, IOError):
        font = ImageFont.load_default()

    for box, conf, name in zip(result.boxes, result.confidences, result.class_names):
        x1, y1, x2, y2 = [int(v) for v in box]
        label = f"{name}  {conf:.2f}"

        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=DEFAULT_BOX_COLOR, width=2)

        # Draw filled label background
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(text_bbox, fill=DEFAULT_BOX_COLOR)
        draw.text((x1, y1), label, fill=DEFAULT_TXT_COLOR, font=font)

    return vis_img


def save_detection(
    vis_image  : Image.Image,
    output_dir : Path,
    filename   : str = "detected.png",
) -> Path:
    """
    Save the detection visualisation image to disk.

    Parameters
    ----------
    vis_image : PIL.Image.Image
        Annotated image returned by visualize_detection().
    output_dir : Path
        Directory to write into (created if absent).
    filename : str
        Output filename. Default 'detected.png'.

    Returns
    -------
    Path
        Absolute path of the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = (output_dir / filename).resolve()
    vis_image.save(str(out_path))

    log.info("save_detection() — saved to %s", out_path)
    return out_path


def benchmark_detection(
    enh_model  : Any,
    yolo_model : Any,
    pil_image  : Image.Image,
    device     : torch.device,
    runs       : int = 20,
) -> dict[str, float]:
    """
    Measure the average end-to-end speed of the enhance + detect pipeline.

    One warm-up pass is executed first (not counted) to eliminate
    initialisation overhead from the timing measurement.

    Parameters
    ----------
    enh_model : DrishtiEnhance
        Enhancement model.
    yolo_model : YOLO
        YOLO detection model.
    pil_image : PIL.Image.Image
        Input image used for repeated benchmarking.
    device : torch.device
        Compute device.
    runs : int
        Number of timed passes. Default 20.

    Returns
    -------
    dict[str, float]
        {
            "avg_total_ms"   : average end-to-end time per image (ms),
            "avg_enhance_ms" : average enhancement time (ms),
            "avg_detect_ms"  : average detection time (ms),
            "fps"            : frames per second estimate,
        }
    """
    log.info("benchmark_detection() — %d passes (1 warm-up) ...", runs)

    # Warm-up (not counted)
    run_detection(enh_model, yolo_model, pil_image, device)

    totals = {"enhance": 0.0, "detect": 0.0, "total": 0.0}

    for _ in range(runs):
        res, _, _ = run_detection(enh_model, yolo_model, pil_image, device)
        totals["enhance"] += res.enhance_ms
        totals["detect"]  += res.detect_ms
        totals["total"]   += res.total_ms

    avg_total = totals["total"] / runs
    return {
        "avg_total_ms"   : avg_total,
        "avg_enhance_ms" : totals["enhance"] / runs,
        "avg_detect_ms"  : totals["detect"]  / runs,
        "fps"            : 1000.0 / avg_total if avg_total > 0 else 0.0,
    }


# ===========================================================================
# Acceptance-criteria entry point
# ===========================================================================

if __name__ == "__main__":
    SEPARATOR = "=" * 56

    # -----------------------------------------------------------------------
    # Device
    # -----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print(SEPARATOR)
    print("  DrishtiAI2 — Enhancement + Detection Pipeline")
    print(SEPARATOR)
    print(f"  Device : {device}")
    print()

    # -----------------------------------------------------------------------
    # Load models
    # -----------------------------------------------------------------------
    print("  Loading DrishtiEnhance ...")
    enh_model = load_enhancement_model(device)

    print("  Loading YOLO ...")
    yolo_model = load_yolo_model(DEFAULT_YOLO)
    eval_mode(yolo_model)

    # -----------------------------------------------------------------------
    # Create a synthetic test image (640×480 random noise)
    # so the script runs without requiring an external image file
    # -----------------------------------------------------------------------
    dummy_arr = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    test_pil  = Image.fromarray(dummy_arr)

    # -----------------------------------------------------------------------
    # Run pipeline
    # -----------------------------------------------------------------------
    print()
    print("  Running Enhancement ...")
    print("  Running Detection ...")

    result, inp_t, out_t = run_detection(
        enh_model, yolo_model, test_pil, device
    )

    # -----------------------------------------------------------------------
    # Visualise (in memory only — no disk write unless save_detection() called)
    # -----------------------------------------------------------------------
    enhanced_pil = postprocess(out_t)
    vis_img = visualize_detection(enhanced_pil, result)

    # -----------------------------------------------------------------------
    # Print acceptance-criteria summary
    # -----------------------------------------------------------------------
    print()
    print("  Detection Complete")
    print(SEPARATOR)
    print(f"  Number of objects detected : {result.n_detections}")
    print(f"  Average confidence         : {result.avg_confidence:.4f}")
    print(f"  Enhancement time           : {result.enhance_ms:.2f} ms")
    print(f"  Detection time             : {result.detect_ms:.2f} ms")
    print(f"  Total inference time       : {result.total_ms:.2f} ms")
    print(SEPARATOR)
    print()
