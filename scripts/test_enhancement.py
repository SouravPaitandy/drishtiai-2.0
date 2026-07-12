"""
scripts/test_enhancement.py
============================
Inference script for DrishtiEnhance V1.
Project : DrishtiAI2

Loads an image, runs it through DrishtiEnhance, saves the enhanced output,
and displays a side-by-side comparison.

This module is structured as a collection of pure functions so each piece
(load, enhance, save, display) can be imported directly into:
  - trainer/  (training pipeline visualisations)
  - streamlit/ (live Streamlit app)

Usage:
    python scripts/test_enhancement.py --image path/to/image.jpg
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (safe on all machines)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path setup — allow imports from project root regardless of CWD
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhancement_net.models.enhancement.enhancement_net import DrishtiEnhance

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_DIR = Path("outputs/images")
DEVICE = torch.device("cpu")   # CPU-only, no CUDA required


# ===========================================================================
# Pure utility functions  (re-usable in trainer + Streamlit)
# ===========================================================================

def load_image_as_tensor(image_path: str | Path) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Load an image from disk and convert it to a normalised PyTorch tensor.

    Parameters
    ----------
    image_path : str | Path
        Absolute or relative path to any PIL-readable image file.

    Returns
    -------
    tensor : torch.Tensor
        Shape (1, 3, H, W), dtype float32, values in [0.0, 1.0].
    original_size : tuple[int, int]
        (width, height) of the original image before any conversion.
    """
    img = Image.open(image_path).convert("RGB")
    original_size = img.size                      # (width, height) — PIL convention

    # PIL → NumPy → Tensor (H, W, C) → (C, H, W) → (1, C, H, W)
    arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    return tensor, original_size


def run_enhancement(
    model: nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device = DEVICE,
) -> tuple[torch.Tensor, float]:
    """
    Run a single forward pass through DrishtiEnhance.

    Parameters
    ----------
    model : nn.Module
        A loaded DrishtiEnhance (or compatible) model in eval mode.
    input_tensor : torch.Tensor
        Shape (1, 3, H, W), values in [0.0, 1.0].
    device : torch.device
        Target compute device.

    Returns
    -------
    output_tensor : torch.Tensor
        Shape (1, 3, H, W), values in [0.0, 1.0].
    elapsed_ms : float
        Wall-clock inference time in milliseconds.
    """
    model = model.to(device)
    input_tensor = input_tensor.to(device)

    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        output = model(input_tensor)
        t1 = time.perf_counter()

    return output.cpu(), (t1 - t0) * 1000.0


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a (1, 3, H, W) or (3, H, W) float tensor in [0, 1] to a PIL Image.

    Reusable helper for saving or displaying individual frames.
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)          # drop batch dimension
    arr = (tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def save_enhanced_image(
    output_tensor: torch.Tensor,
    output_dir: str | Path,
    stem: str,
    suffix: str = "_enhanced",
    ext: str = ".jpg",
) -> Path:
    """
    Save the enhanced tensor to disk as an image file.

    Parameters
    ----------
    output_tensor : torch.Tensor
        Shape (1, 3, H, W) or (3, H, W).
    output_dir : str | Path
        Directory to write the output image into (created if absent).
    stem : str
        Original filename stem (without extension), e.g. "street".
    suffix : str
        Appended to *stem* before the extension. Default "_enhanced".
    ext : str
        File extension including dot. Default ".jpg".

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / f"{stem}{suffix}{ext}"
    pil_img = tensor_to_pil(output_tensor)
    pil_img.save(str(out_path))

    return out_path.resolve()


def save_comparison_figure(
    original_tensor: torch.Tensor,
    enhanced_tensor: torch.Tensor,
    output_dir: str | Path,
    stem: str,
) -> Path:
    """
    Save a side-by-side matplotlib figure of the original and enhanced image.

    Parameters
    ----------
    original_tensor : torch.Tensor
        Shape (1, 3, H, W) — raw input image.
    enhanced_tensor : torch.Tensor
        Shape (1, 3, H, W) — enhanced output image.
    output_dir : str | Path
        Directory to write the figure into.
    stem : str
        Original filename stem, used to name the comparison file.

    Returns
    -------
    Path
        Absolute path to the saved comparison PNG.
    """
    orig_pil = tensor_to_pil(original_tensor)
    enh_pil  = tensor_to_pil(enhanced_tensor)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("DrishtiEnhance V1 — Inference Result", fontsize=14, fontweight="bold")

    axes[0].imshow(orig_pil)
    axes[0].set_title("Original", fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(enh_pil)
    axes[1].set_title("Enhanced (DrishtiEnhance)", fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_path = out_dir / f"{stem}_comparison.png"
    fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return fig_path.resolve()


# ===========================================================================
# High-level orchestrator
# ===========================================================================

def infer(image_path: str | Path, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> dict:
    """
    End-to-end inference pipeline.

    Loads the image, runs DrishtiEnhance, saves outputs, and returns a result
    dictionary that can be consumed by the Streamlit app or training scripts.

    Parameters
    ----------
    image_path : str | Path
        Input image file.
    output_dir : str | Path
        Directory to write enhanced image and comparison figure.

    Returns
    -------
    dict with keys:
        original_size   : (width, height)
        inference_ms    : float
        enhanced_path   : Path
        comparison_path : Path
    """
    image_path = Path(image_path)
    stem = image_path.stem

    # 1. Load
    input_tensor, original_size = load_image_as_tensor(image_path)

    # 2. Model
    model = DrishtiEnhance()

    # 3. Enhance
    output_tensor, elapsed_ms = run_enhancement(model, input_tensor)

    # 4. Save outputs
    enhanced_path   = save_enhanced_image(output_tensor, output_dir, stem)
    comparison_path = save_comparison_figure(input_tensor, output_tensor, output_dir, stem)

    return {
        "original_size"   : original_size,
        "inference_ms"    : elapsed_ms,
        "enhanced_path"   : enhanced_path,
        "comparison_path" : comparison_path,
    }


# ===========================================================================
# CLI entry point
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DrishtiEnhance V1 — single-image inference"
    )
    parser.add_argument(
        "--image", "-i",
        type=str,
        required=True,
        help="Path to the input image (JPEG, PNG, BMP …)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    print()
    print("=" * 52)
    print("  DrishtiEnhance V1 - Inference")
    print("=" * 52)
    print(f"  Input image : {args.image}")

    result = infer(args.image, args.output_dir)

    w, h = result["original_size"]
    print(f"  Image size  : {w} x {h} px")
    print(f"  Inference   : {result['inference_ms']:.2f} ms")
    print(f"  Saved to    : {result['enhanced_path']}")
    print(f"  Comparison  : {result['comparison_path']}")
    print("=" * 52)
    print()
