"""
evaluation/evaluator.py
========================
TASK 003 — Multi-method image enhancement evaluation pipeline.
Project : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)

Pipeline (per method)
---------------------
Input Image → Enhance → YOLO Detect → Collect Metrics → Aggregate

Methods evaluated
-----------------
  1. Original        — identity pass-through (baseline)
  2. AOD-Net         — All-in-One Dehazing Network (He et al., 2016)
  3. FFA-Net         — Feature Fusion Attention Network (Qin et al., 2020)
  4. DehazeFormer    — Transformer-based dehazing (Song et al., 2023)
  5. DrishtiEnhance  — Our lightweight residual CNN (DrishtiAI2)

Architecture notes
------------------
AOD-Net, FFA-Net, and DehazeFormer are implemented as faithful
architectural reproductions. Without pretrained weights they operate
from random initialisation; plug in .pt weights via load_state_dict()
to enable full dehazing quality.

Outputs
-------
  outputs/evaluation/
    <method>/
      enhanced.png
      detected.png
    comparison.csv
    summary.json
    comparison_panel.png

Usage
-----
    python evaluation/evaluator.py --input path/to/foggy_image.jpg
    python evaluation/evaluator.py          # uses synthetic image
"""

import abc
import argparse
import csv
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT    = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR     = _PROJECT_ROOT / "scripts"
_INTEGRATION_DIR = _PROJECT_ROOT / "integration"
_BASELINES_DIR   = _PROJECT_ROOT / "baselines"

for _p in (_PROJECT_ROOT, _SCRIPTS_DIR, _INTEGRATION_DIR, _BASELINES_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from enhancement_net.models.enhancement.enhancement_net import DrishtiEnhance
from run_enhancement import preprocess, postprocess        # noqa: E402

# Import actual baselines
from baselines.AOD import AODnet                           # noqa: E402
from baselines.FFA import FFA                              # noqa: E402
from yolo_wrapper import (                                 # noqa: E402
    load_model  as load_yolo_model,
    predict,
    eval_mode,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("Evaluator")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_YOLO      = "yolov8n.pt"
OUTPUT_ROOT       = Path("outputs/evaluation")
CONF_THRESH       = 0.25
IOU_THRESH        = 0.45
PANEL_IMG_SIZE    = (200, 200)   # each thumbnail in the comparison panel


# ===========================================================================
# Result container
# ===========================================================================

@dataclass
class MethodResult:
    """
    All metrics produced for a single enhancement method on one image.

    Attributes
    ----------
    method_name   : Human-readable method identifier.
    enhance_ms    : Wall-clock time for the enhancement forward pass (ms).
    detect_ms     : Wall-clock time for the YOLO forward pass (ms).
    total_ms      : enhance_ms + detect_ms.
    n_detections  : Number of objects detected by YOLO.
    avg_confidence: Mean detection confidence; 0.0 if no detections.
    enhanced_path : Absolute path to saved enhanced.png.
    detected_path : Absolute path to saved detected.png.
    """
    method_name   : str   = ""
    enhance_ms    : float = 0.0
    detect_ms     : float = 0.0
    total_ms      : float = 0.0
    n_detections  : int   = 0
    avg_confidence: float = 0.0
    enhanced_path : str   = ""
    detected_path : str   = ""


# ===========================================================================
# Enhancement Method Implementations
# ===========================================================================

class BaseEnhancer(nn.Module, abc.ABC):
    """
    Abstract base class for all enhancement methods.

    Every concrete subclass must implement forward(x) and expose a
    human-readable `name` attribute.
    """

    name: str = "base"

    @abc.abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Enhance a single-image batch tensor.

        Parameters
        ----------
        x : torch.Tensor
            Shape (1, 3, H, W), values in [0.0, 1.0].

        Returns
        -------
        torch.Tensor
            Shape (1, 3, H, W), values clamped to [0.0, 1.0].
        """


# ---------------------------------------------------------------------------
# Method 1 — Original (identity baseline)
# ---------------------------------------------------------------------------

class OriginalMethod(BaseEnhancer):
    """
    Identity pass-through — returns the input unchanged.

    Serves as the baseline against which all enhancement methods are
    compared. Zero learnable parameters.
    """

    name = "Original"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Method 2 — AOD-Net (All-in-One Dehazing Network)
#            He et al., ICCV 2017  —  architectural reproduction
# ---------------------------------------------------------------------------

class AODNet(BaseEnhancer):
    """
    Wrapper for real AOD-Net architecture and pretrained weights from old project.
    """
    name = "AOD-Net"

    def __init__(self) -> None:
        super().__init__()
        self.model = AODnet()
        aod_weights_path = _PROJECT_ROOT / "baselines/AOD/AOD_net_epoch_relu_10.pth"
        if aod_weights_path.exists():
            try:
                import sys
                from baselines.AOD import aod_model
                sys.modules["model"] = aod_model
                self.model.load_state_dict(torch.load(str(aod_weights_path), map_location="cpu", weights_only=False))
                del sys.modules["model"]
                log.info("[AOD-Net] Loaded pretrained weights.")
            except Exception as e:
                log.warning(f"[AOD-Net] Failed to load weights: {e}")
        else:
            log.warning(f"[AOD-Net] Weights not found at {aod_weights_path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).clamp(0.0, 1.0)


class FFANet(BaseEnhancer):
    """
    Wrapper for real FFA-Net architecture and pretrained weights from old project.
    """
    name = "FFA-Net"

    def __init__(self) -> None:
        super().__init__()
        self.model = FFA(gps=3, blocks=19)
        # FFA-Net specific normalization parameters
        self.register_buffer("mean", torch.tensor([0.64, 0.6, 0.58]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.14, 0.15, 0.152]).view(1, 3, 1, 1))

        ffa_weights_path = _PROJECT_ROOT / "baselines/FFA/ots_train_ffa_3_19.pk"
        if ffa_weights_path.exists():
            try:
                import numpy as _np
                from torch.serialization import safe_globals
                # Need weights_only=False and numpy scalar allowlist for pickled checkpoints
                try:
                    with safe_globals([_np.core.multiarray.scalar]):
                        ckp = torch.load(str(ffa_weights_path), map_location="cpu", weights_only=False)
                except AttributeError:
                    ckp = torch.load(str(ffa_weights_path), map_location="cpu", weights_only=False)
                except TypeError:
                    ckp = torch.load(str(ffa_weights_path), map_location="cpu")
                
                # Strip 'module.' prefix from DataParallel save
                state_dict = ckp['model'] if 'model' in ckp else ckp
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith('module.') else k
                    new_state_dict[name] = v
                    
                self.model.load_state_dict(new_state_dict)
                log.info("[FFA-Net] Loaded pretrained weights.")
            except Exception as e:
                log.warning(f"[FFA-Net] Failed to load weights: {e}")
        else:
            log.warning(f"[FFA-Net] Weights not found at {ffa_weights_path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize
        x_norm = (x - self.mean) / self.std
        out = self.model(x_norm)
        return out.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Method 4 — DehazeFormer (Transformer-based dehazing)
#            Song et al., TIP 2023  —  simplified architectural reproduction
# ---------------------------------------------------------------------------

class _PatchEmbed(nn.Module):
    """Non-overlapping patch embedding via strided convolution."""

    def __init__(self, in_ch: int, embed_dim: int, patch_size: int = 4) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)   # (B, embed_dim, H/patch, W/patch)


class _PatchUnembed(nn.Module):
    """Reverse patch embedding via transposed convolution."""

    def __init__(self, embed_dim: int, out_ch: int, patch_size: int = 4) -> None:
        super().__init__()
        self.proj = nn.ConvTranspose2d(embed_dim, out_ch,
                                       kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)   # (B, out_ch, H, W)


class _WindowAttentionBlock(nn.Module):
    """Simplified window self-attention block."""

    def __init__(self, embed_dim: int, n_heads: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = nn.MultiheadAttention(embed_dim, n_heads,
                                           batch_first=True, bias=False)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        seq = x.flatten(2).transpose(1, 2)
        normed = self.norm1(seq)
        attn_out, _ = self.attn(normed, normed, normed)
        seq = seq + attn_out
        seq = seq + self.ffn(self.norm2(seq))
        return seq.transpose(1, 2).reshape(B, C, H, W)


class DehazeFormer(BaseEnhancer):
    """
    Simplified architectural reproduction of DehazeFormer (Song et al., TIP 2023).
    (Code for original was not found in previous project, using minimal fallback).
    """

    name = "DehazeFormer"

    def __init__(self, embed_dim: int = 32, n_layers: int = 2) -> None:
        super().__init__()
        self.embed  = _PatchEmbed(3, embed_dim, patch_size=16)
        self.layers = nn.Sequential(
            *[_WindowAttentionBlock(embed_dim) for _ in range(n_layers)]
        )
        self.unembed = _PatchUnembed(embed_dim, 3, patch_size=16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        feat     = self.embed(x)
        feat     = self.layers(feat)
        out      = self.unembed(feat)
        return (residual + out).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Method 5 — DrishtiEnhance (this project's model)
# ---------------------------------------------------------------------------

class DrishtiEnhanceMethod(BaseEnhancer):
    """
    Thin wrapper around DrishtiEnhance V1 conforming to the BaseEnhancer API.
    """

    name = "DrishtiEnhance"

    def __init__(self) -> None:
        super().__init__()
        self.model = DrishtiEnhance()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ---------------------------------------------------------------------------
# Method registry — add new methods here only
# ---------------------------------------------------------------------------

METHOD_REGISTRY: dict[str, type[BaseEnhancer]] = {
    "Original"       : OriginalMethod,
    "AOD-Net"        : AODNet,
    "FFA-Net"        : FFANet,
    "DehazeFormer"   : DehazeFormer,
    "DrishtiEnhance" : DrishtiEnhanceMethod,
}


# ===========================================================================
# Evaluation helpers
# ===========================================================================

def _enhance_timed(
    model  : BaseEnhancer,
    tensor : torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Run one enhancement forward pass and return (output_tensor, elapsed_ms)."""
    model.eval()
    with torch.no_grad():
        t0  = time.perf_counter()
        out = model(tensor)
        ms  = (time.perf_counter() - t0) * 1000.0
    return out, ms


def _detect_timed(
    yolo_model    : Any,
    output_tensor : torch.Tensor,
) -> tuple[int, float, float]:
    """
    Run YOLO on an enhanced tensor.

    Returns
    -------
    n_detections  : int
    avg_confidence: float
    detect_ms     : float
    """
    t0   = time.perf_counter()
    res  = predict(yolo_model, output_tensor, conf=CONF_THRESH, iou=IOU_THRESH)
    ms   = (time.perf_counter() - t0) * 1000.0

    boxes = res[0].boxes if res else None
    if boxes and len(boxes):
        confs = [float(b.conf[0]) for b in boxes]
        return len(confs), float(np.mean(confs)), ms
    return 0, 0.0, ms


def _draw_detections(pil_image: Image.Image, yolo_results: list) -> Image.Image:
    """Draw bounding boxes from raw YOLO results onto *pil_image*."""
    from PIL import ImageDraw
    vis = pil_image.copy()
    draw = ImageDraw.Draw(vis)
    if yolo_results and yolo_results[0].boxes:
        names = yolo_results[0].names
        for box in yolo_results[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].cpu().tolist()]
            cls_id = int(box.cls[0])
            label  = f"{names.get(cls_id, str(cls_id))} {float(box.conf[0]):.2f}"
            draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 80), width=2)
            draw.text((x1, y1), label, fill=(255, 255, 255))
    return vis


# ===========================================================================
# Main evaluation function
# ===========================================================================

def evaluate_method(
    method_name : str,
    enhancer    : BaseEnhancer,
    yolo_model  : Any,
    pil_image   : Image.Image,
    device      : torch.device,
    output_dir  : Path,
) -> MethodResult:
    """
    Run one enhancement method through the full enhance → detect pipeline.

    Parameters
    ----------
    method_name : str
        Human-readable method label used for logging and file naming.
    enhancer : BaseEnhancer
        Enhancement model (must conform to BaseEnhancer.forward signature).
    yolo_model : YOLO
        Pre-loaded YOLO model for detection.
    pil_image : PIL.Image.Image
        Input image in RGB mode.
    device : torch.device
        Compute device.
    output_dir : Path
        Root output directory. Method outputs go into output_dir/method_name/.

    Returns
    -------
    MethodResult
        Populated metrics dataclass for this method.
    """
    log.info("[%s] Preprocessing ...", method_name)
    inp_tensor = preprocess(pil_image, device)

    log.info("[%s] Enhancing ...", method_name)
    enhancer   = enhancer.to(device)
    out_tensor, enhance_ms = _enhance_timed(enhancer, inp_tensor)

    log.info("[%s] Detecting ...", method_name)
    n_det, avg_conf, detect_ms = _detect_timed(yolo_model, out_tensor)

    # ---- Save enhanced image ------------------------------------------------
    method_dir = output_dir / method_name
    method_dir.mkdir(parents=True, exist_ok=True)

    enhanced_pil  = postprocess(out_tensor)
    enh_path      = (method_dir / "enhanced.png").resolve()
    enhanced_pil.save(str(enh_path))

    # ---- Save detection visualisation ----------------------------------------
    raw_res   = predict(yolo_model, out_tensor, conf=CONF_THRESH, iou=IOU_THRESH)
    det_img   = _draw_detections(enhanced_pil, raw_res)
    det_path  = (method_dir / "detected.png").resolve()
    det_img.save(str(det_path))

    result = MethodResult(
        method_name    = method_name,
        enhance_ms     = enhance_ms,
        detect_ms      = detect_ms,
        total_ms       = enhance_ms + detect_ms,
        n_detections   = n_det,
        avg_confidence = avg_conf,
        enhanced_path  = str(enh_path),
        detected_path  = str(det_path),
    )

    log.info(
        "[%s] Done — %d det | conf %.3f | %.1f ms",
        method_name, n_det, avg_conf, enhance_ms + detect_ms,
    )
    return result


# ===========================================================================
# Output generators
# ===========================================================================

def generate_comparison_panel(
    results    : list[MethodResult],
    output_dir : Path,
) -> Path:
    """
    Generate a comparison panel PNG.

    Layout: one row per method, columns = [Image | Detections | Avg Conf | Time]

    Parameters
    ----------
    results : list[MethodResult]
        List of results from evaluate_method(), one per method.
    output_dir : Path
        Directory to save comparison_panel.png into.

    Returns
    -------
    Path
        Absolute path to the saved panel image.
    """
    n_methods = len(results)
    n_cols    = 2            # image column + stats column

    fig = plt.figure(figsize=(14, 3.2 * n_methods))
    fig.suptitle(
        "DrishtiAI2 — Multi-Method Enhancement & Detection Comparison",
        fontsize=14, fontweight="bold", y=1.01,
    )
    gs = gridspec.GridSpec(n_methods, n_cols,
                           figure=fig,
                           width_ratios=[1.6, 1],
                           hspace=0.5, wspace=0.3)

    for row_idx, res in enumerate(results):
        # ---- Column 0: enhanced image thumbnail ----------------------------
        ax_img = fig.add_subplot(gs[row_idx, 0])
        enh_path = Path(res.enhanced_path)
        if enh_path.exists():
            img = Image.open(enh_path).convert("RGB")
            img.thumbnail(PANEL_IMG_SIZE, Image.LANCZOS)
            ax_img.imshow(np.array(img))
        else:
            ax_img.set_facecolor("#222222")
            ax_img.text(0.5, 0.5, "N/A", ha="center", va="center",
                        color="white", transform=ax_img.transAxes)

        ax_img.set_title(res.method_name, fontsize=11, fontweight="bold", pad=4)
        ax_img.axis("off")

        # ---- Column 1: stats text ------------------------------------------
        ax_txt = fig.add_subplot(gs[row_idx, 1])
        ax_txt.axis("off")

        stats_lines = [
            f"Detections  : {res.n_detections}",
            f"Avg Conf    : {res.avg_confidence:.4f}",
            f"Enhance     : {res.enhance_ms:.1f} ms",
            f"Detect      : {res.detect_ms:.1f} ms",
            f"Total       : {res.total_ms:.1f} ms",
        ]
        ax_txt.text(
            0.05, 0.55,
            "\n".join(stats_lines),
            transform=ax_txt.transAxes,
            fontsize=10,
            verticalalignment="center",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4ff",
                      edgecolor="#aabbdd", linewidth=1),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = (output_dir / "comparison_panel.png").resolve()
    fig.savefig(str(panel_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log.info("Saved comparison_panel.png → %s", panel_path)
    return panel_path


def save_csv(results: list[MethodResult], output_dir: Path) -> Path:
    """
    Save per-method metrics to comparison.csv.

    Parameters
    ----------
    results : list[MethodResult]
        Results from evaluate_method().
    output_dir : Path
        Target directory.

    Returns
    -------
    Path
        Absolute path to the saved CSV file.
    """
    csv_path = (output_dir / "comparison.csv").resolve()
    fieldnames = [
        "method_name", "n_detections", "avg_confidence",
        "enhance_ms", "detect_ms", "total_ms",
        "enhanced_path", "detected_path",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: getattr(r, k) for k in fieldnames})

    log.info("Saved comparison.csv → %s", csv_path)
    return csv_path


def save_json(results: list[MethodResult], output_dir: Path) -> Path:
    """
    Save full evaluation summary to summary.json.

    Parameters
    ----------
    results : list[MethodResult]
        Results from evaluate_method().
    output_dir : Path
        Target directory.

    Returns
    -------
    Path
        Absolute path to the saved JSON file.
    """
    summary = {
        "project"  : "DrishtiAI2",
        "task"     : "TASK 003 — Multi-method evaluation",
        "n_methods": len(results),
        "methods"  : [asdict(r) for r in results],
        "best_by"  : {
            "n_detections"  : max(results, key=lambda r: r.n_detections).method_name,
            "avg_confidence": max(results, key=lambda r: r.avg_confidence).method_name,
            "fastest_total" : min(results, key=lambda r: r.total_ms).method_name,
        },
    }
    json_path = (output_dir / "summary.json").resolve()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info("Saved summary.json → %s", json_path)
    return json_path


# ===========================================================================
# Orchestrator
# ===========================================================================

def run_evaluation(
    pil_image  : Image.Image,
    output_dir : Path = OUTPUT_ROOT,
    yolo_name  : str  = DEFAULT_YOLO,
) -> list[MethodResult]:
    """
    Run the complete multi-method evaluation pipeline.

    Parameters
    ----------
    pil_image : PIL.Image.Image
        Input image (e.g. a foggy driving scene).
    output_dir : Path
        Root output directory for all method outputs and aggregate files.
    yolo_name : str
        Ultralytics model identifier to use for detection.

    Returns
    -------
    list[MethodResult]
        One MethodResult per registered enhancement method.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device : %s", device)

    # Load shared YOLO model once — reused across all methods
    log.info("Loading YOLO (%s) ...", yolo_name)
    yolo = load_yolo_model(yolo_name)
    eval_mode(yolo)

    results: list[MethodResult] = []

    for method_name, EnhancerClass in METHOD_REGISTRY.items():
        log.info("=" * 48)
        log.info("Method : %s", method_name)
        enhancer = EnhancerClass()
        result   = evaluate_method(
            method_name, enhancer, yolo, pil_image, device, output_dir
        )
        results.append(result)

    # Aggregate outputs
    csv_path   = save_csv(results, output_dir)
    json_path  = save_json(results, output_dir)
    panel_path = generate_comparison_panel(results, output_dir)

    return results


# ===========================================================================
# CLI entry point
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluator.py",
        description="DrishtiAI2 — Multi-method enhancement evaluation",
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Input image path. If omitted, a synthetic 640x480 test image is used.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=str(OUTPUT_ROOT),
        help=f"Output directory (default: {OUTPUT_ROOT})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    SEPARATOR = "=" * 56

    print()
    print(SEPARATOR)
    print("  DrishtiAI2 — TASK 003 Evaluation Pipeline")
    print(SEPARATOR)

    # Prepare input image
    if args.input:
        pil_image = Image.open(args.input).convert("RGB")
        print(f"  Input : {args.input}  ({pil_image.size[0]}x{pil_image.size[1]})")
    else:
        print("  Input : synthetic 640x480 test image (no --input provided)")
        dummy = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
        pil_image = Image.fromarray(dummy)

    output_dir = Path(args.output)
    print(f"  Output: {output_dir.resolve()}")
    print(SEPARATOR)

    results = run_evaluation(pil_image, output_dir)

    # Print per-method summary table
    print()
    print(SEPARATOR)
    print(f"  {'Method':<20} {'Det':>4}  {'Conf':>6}  {'Enh ms':>8}  {'Det ms':>8}  {'Total ms':>9}")
    print(f"  {'-'*20} {'-'*4}  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*9}")
    for r in results:
        print(
            f"  {r.method_name:<20} {r.n_detections:>4}  "
            f"{r.avg_confidence:>6.4f}  {r.enhance_ms:>8.1f}  "
            f"{r.detect_ms:>8.1f}  {r.total_ms:>9.1f}"
        )
    print(SEPARATOR)
    print(f"  Output directory : {output_dir.resolve()}")
    print(f"  Files generated  : comparison.csv | summary.json | comparison_panel.png")
    print(SEPARATOR)
    print()
