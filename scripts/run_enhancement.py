"""
scripts/run_enhancement.py
===========================
TASK 001 — Complete image enhancement inference pipeline for DrishtiEnhance V1.
Project : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)

Pipeline (single image)
------------------------
Input Image
  → load_model()        Load DrishtiEnhance V1 onto CPU / CUDA
  → load_image()        Open and validate the input file
  → preprocess()        PIL → normalised float tensor on device
  → enhance()           Forward pass through DrishtiEnhance
  → postprocess()       Tensor → PIL image
  → save_output()       Write original.png + enhanced.png to disk
  → create_comparison() 3-panel figure: Original | Diff Heatmap | Enhanced
  → benchmark()         Optional speed measurement

Batch Pipeline
--------------
Input Directory
  → process_batch()     Recursively find all supported images, preserve
                        folder hierarchy, enhance each image, save to the
                        output directory and write enhancement_summary.csv.

Usage
-----
    # Single image
    python scripts/run_enhancement.py --input image.png
    python scripts/run_enhancement.py --input image.jpg --output outputs/enhancement/ --benchmark

    # Batch mode (directory)
    python scripts/run_enhancement.py --input data/FoggyDriving/images --output outputs/drishtienhance

Supported Formats
-----------------
    PNG, JPG, JPEG

Device
------
    Automatically uses CUDA if available, otherwise falls back to CPU.
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")       # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# ---------------------------------------------------------------------------
# Project root on sys.path — allows importing enhancement_net from any CWD
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enhancement_net.models.enhancement.enhancement_net import DrishtiEnhance, count_parameters

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
log = logging.getLogger("DrishtiEnhance")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_OUTPUT_DIR   = Path("outputs/enhancement")
BATCH_OUTPUT_DIR     = Path("outputs/drishtienhance")
CSV_FILENAME         = "enhancement_summary.csv"


# ===========================================================================
# Core Functions
# ===========================================================================

def load_model(device: torch.device, weights_path: str = None) -> nn.Module:
    """
    Instantiate DrishtiEnhance V1 and move it to *device*.

    Parameters
    ----------
    device : torch.device
        Target compute device (cpu or cuda).
    weights_path : str
        Path to weights file to load.

    Returns
    -------
    nn.Module
        Model in evaluation mode, ready for inference.
    """
    log.info("Loading DrishtiEnhance V1 ...")
    model = DrishtiEnhance()
    if weights_path and Path(weights_path).exists():
        log.info(f"Loading weights from {weights_path}")
        checkpoint = torch.load(weights_path, map_location=device)
        # Handle state dict if it's nested (e.g. from our trainer)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    log.info("Model loaded — %d trainable parameters", count_parameters(model))
    return model


def load_image(image_path: Path) -> Image.Image:
    """
    Open and validate the input image.

    Parameters
    ----------
    image_path : Path
        Path to the input image file.

    Returns
    -------
    PIL.Image.Image
        Image loaded in RGB mode.

    Raises
    ------
    FileNotFoundError
        If the image file does not exist.
    ValueError
        If the file extension is not supported.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{image_path.suffix}'. "
            f"Accepted: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    log.info("Loading image: %s", image_path)
    return Image.open(image_path).convert("RGB")


def preprocess(pil_image: Image.Image, device: torch.device) -> torch.Tensor:
    """
    Convert a PIL image to a normalised PyTorch tensor on *device*.

    Conversion chain
    ----------------
        PIL (H, W, 3) uint8  →  NumPy float32 / 255  →  Tensor (1, 3, H, W)

    Parameters
    ----------
    pil_image : PIL.Image.Image
        Input image in RGB mode.
    device : torch.device
        Target compute device.

    Returns
    -------
    torch.Tensor
        Shape (1, 3, H, W), dtype float32, values in [0.0, 1.0].
    """
    arr    = np.array(pil_image, dtype=np.float32) / 255.0   # (H, W, 3)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    return tensor.to(device)


def enhance(model: nn.Module, input_tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    """
    Run a single forward pass through DrishtiEnhance.

    Parameters
    ----------
    model : nn.Module
        DrishtiEnhance model in eval mode.
    input_tensor : torch.Tensor
        Shape (1, 3, H, W), values in [0.0, 1.0].

    Returns
    -------
    output_tensor : torch.Tensor
        Shape (1, 3, H, W), values clamped to [0.0, 1.0]. Lives on the same
        device as *input_tensor*.
    elapsed_ms : float
        Wall-clock inference time in milliseconds.
    """
    with torch.no_grad():
        t0 = time.perf_counter()
        output = model(input_tensor)
        t1 = time.perf_counter()

    elapsed_ms = (t1 - t0) * 1000.0
    log.info("Inference complete — %.2f ms", elapsed_ms)
    return output, elapsed_ms


def postprocess(output_tensor: torch.Tensor) -> Image.Image:
    """
    Convert the enhanced tensor back to a PIL image.

    The tensor is:
        1. Moved to CPU.
        2. Batch dimension dropped (4D → 3D).
        3. Permuted from (C, H, W) to (H, W, C).
        4. Scaled to uint8 and wrapped in PIL.

    Parameters
    ----------
    output_tensor : torch.Tensor
        Shape (1, 3, H, W) or (3, H, W), values in [0.0, 1.0].

    Returns
    -------
    PIL.Image.Image
        Enhanced image in RGB mode.
    """
    tensor = output_tensor.cpu()
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)                            # (3, H, W)
    arr = (tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def save_output(
    original_pil  : Image.Image,
    enhanced_pil  : Image.Image,
    output_dir    : Path,
) -> dict[str, Path]:
    """
    Persist the original and enhanced images to *output_dir*.

    Parameters
    ----------
    original_pil : PIL.Image.Image
        The input image (unchanged).
    enhanced_pil : PIL.Image.Image
        The DrishtiEnhance output image.
    output_dir : Path
        Destination directory (created if absent).

    Returns
    -------
    dict[str, Path]
        Mapping of  {"original": ..., "enhanced": ...}  to absolute file paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "original" : output_dir / "original.png",
        "enhanced" : output_dir / "enhanced.png",
    }

    original_pil.save(str(paths["original"]))
    enhanced_pil.save(str(paths["enhanced"]))

    log.info("Saved original  → %s", paths["original"])
    log.info("Saved enhanced  → %s", paths["enhanced"])

    return {k: v.resolve() for k, v in paths.items()}


def create_comparison(
    original_pil    : Image.Image,
    enhanced_pil    : Image.Image,
    output_dir      : Path,
    input_tensor    : torch.Tensor | None = None,
    output_tensor   : torch.Tensor | None = None,
) -> Path:
    """
    Generate and save a 3-panel comparison figure.

    Layout
    ------
    [ Original ] | [ Difference Heatmap ] | [ Enhanced ]

    The difference heatmap is computed as:
        diff = abs(original - enhanced)   — per-pixel, per-channel
        diff_gray = diff.mean(channel)    — collapse to single channel
        diff_norm = diff_gray / diff_gray.max()  — normalise to [0, 1]

    If tensors are not provided, the heatmap panel is skipped and a
    2-panel layout (Original | Enhanced) is rendered instead.

    Parameters
    ----------
    original_pil : PIL.Image.Image
        The original input image.
    enhanced_pil : PIL.Image.Image
        The enhanced output image.
    output_dir : Path
        Directory to save the comparison PNG into.
    input_tensor : torch.Tensor | None
        Shape (1, 3, H, W) — used to compute the difference map.
    output_tensor : torch.Tensor | None
        Shape (1, 3, H, W) — used to compute the difference map.

    Returns
    -------
    Path
        Absolute path to the saved comparison.png.
    """
    has_diff = (input_tensor is not None) and (output_tensor is not None)
    n_panels  = 3 if has_diff else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 6))

    fig.suptitle(
        "DrishtiEnhance V1 — Original | Difference | Enhanced",
        fontsize=15,
        fontweight="bold",
    )

    # Panel 0 — Original
    axes[0].imshow(original_pil)
    axes[0].set_title("Original", fontsize=13)
    axes[0].axis("off")

    if has_diff:
        # ----------------------------------------------------------------
        # Difference heatmap
        # diff shape : (1, 3, H, W) → (H, W, 3) → (H, W) — mean across C
        # ----------------------------------------------------------------
        orig_t = input_tensor.cpu().float()
        enh_t  = output_tensor.cpu().float()
        diff   = (orig_t - enh_t).abs()               # (1, 3, H, W)
        diff_gray = diff.squeeze(0).mean(dim=0)        # (H, W)

        # Normalise to [0, 1] for a clean colourmap display
        d_min, d_max = diff_gray.min(), diff_gray.max()
        if d_max > d_min:
            diff_norm = (diff_gray - d_min) / (d_max - d_min)
        else:
            diff_norm = diff_gray                       # all-zero diff

        diff_np = diff_norm.numpy()                    # (H, W) float32

        im = axes[1].imshow(diff_np, cmap="hot", vmin=0.0, vmax=1.0)
        axes[1].set_title("Difference Heatmap  |  abs(orig - enhanced)", fontsize=11)
        axes[1].axis("off")
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 2 — Enhanced
        axes[2].imshow(enhanced_pil)
        axes[2].set_title("Enhanced (DrishtiEnhance V1)", fontsize=13)
        axes[2].axis("off")
    else:
        # Fallback 2-panel layout (no tensors supplied)
        axes[1].imshow(enhanced_pil)
        axes[1].set_title("Enhanced (DrishtiEnhance V1)", fontsize=13)
        axes[1].axis("off")

    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    comp_path = output_dir / "comparison.png"
    fig.savefig(str(comp_path), dpi=150, bbox_inches="tight")
    plt.close(fig)

    log.info("Saved comparison → %s", comp_path.resolve())
    return comp_path.resolve()


def benchmark(
    model        : nn.Module,
    input_tensor : torch.Tensor,
    runs         : int = 50,
) -> dict[str, float]:
    """
    Measure average inference speed over multiple forward passes.

    A single warm-up pass is run first (not counted) to eliminate
    one-time initialisation overhead from the timing.

    Parameters
    ----------
    model : nn.Module
        DrishtiEnhance model in eval mode.
    input_tensor : torch.Tensor
        Shape (1, 3, H, W) — the tensor to run repeatedly.
    runs : int
        Number of timed forward passes. Default 50.

    Returns
    -------
    dict[str, float]
        {
            "avg_ms"    : average time per image in milliseconds,
            "fps"       : frames per second estimate,
            "total_ms"  : total elapsed time in milliseconds,
        }
    """
    log.info("Benchmarking over %d passes (after 1 warm-up) ...", runs)

    # Warm-up
    with torch.no_grad():
        _ = model(input_tensor)

    t_start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            _ = model(input_tensor)
    t_end = time.perf_counter()

    total_ms = (t_end - t_start) * 1000.0
    avg_ms   = total_ms / runs
    fps      = 1000.0 / avg_ms

    return {"avg_ms": avg_ms, "fps": fps, "total_ms": total_ms}


def process_batch(input_dir: Path, output_dir: Path, model: nn.Module, device: torch.device) -> dict:
    """
    Recursively enhance all supported images under *input_dir*.

    Folder hierarchy is preserved under *output_dir*.  For each image a
    single enhanced PNG is written; no comparison panels or originals are
    duplicated in order to keep disk usage minimal for large datasets.

    A CSV summary file (enhancement_summary.csv) is written to *output_dir*
    upon completion.

    Parameters
    ----------
    input_dir : Path
        Root directory to search recursively for images.
    output_dir : Path
        Root output directory.  Sub-directories mirror *input_dir*.
    model : nn.Module
        DrishtiEnhance model already loaded and in eval mode.
    device : torch.device
        Compute device (cpu or cuda).

    Returns
    -------
    dict
        Summary statistics::

            {
                "total"    : int,   # images found
                "success"  : int,   # successfully enhanced
                "failed"   : int,   # images that raised an exception
                "avg_ms"   : float, # average inference time (ms)
                "avg_fps"  : float, # average FPS
            }
    """
    try:
        from tqdm import tqdm
    except ImportError:
        # Graceful fallback: tqdm is optional
        def tqdm(iterable, **kwargs):  # type: ignore[misc]
            return iterable

    # ------------------------------------------------------------------
    # Discover all images
    # ------------------------------------------------------------------
    image_paths = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    total   = len(image_paths)
    success = 0
    failed  = 0
    times_ms: list[float] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_FILENAME

    log.info("Batch mode: found %d images under %s", total, input_dir)
    log.info("Output root: %s", output_dir)
    log.info("CSV summary: %s", csv_path)

    # ------------------------------------------------------------------
    # CSV setup
    # ------------------------------------------------------------------
    csv_fields = [
        "filename", "input_path", "output_path",
        "width", "height", "inference_time_ms", "status",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()

        # ------------------------------------------------------------------
        # Process images
        # ------------------------------------------------------------------
        for img_path in tqdm(image_paths, desc="Enhancing", unit="img"):
            # Compute output path — preserve sub-directory hierarchy
            try:
                rel = img_path.relative_to(input_dir)
            except ValueError:
                rel = Path(img_path.name)

            out_path = output_dir / rel.with_suffix(".png")
            out_path.parent.mkdir(parents=True, exist_ok=True)

            row: dict = {
                "filename"          : img_path.name,
                "input_path"        : str(img_path),
                "output_path"       : str(out_path),
                "width"             : "",
                "height"            : "",
                "inference_time_ms" : "",
                "status"            : "failed",
            }

            try:
                pil_img        = load_image(img_path)
                w, h           = pil_img.size
                tensor_in      = preprocess(pil_img, device)
                tensor_out, ms = enhance(model, tensor_in)
                enhanced_pil   = postprocess(tensor_out)
                enhanced_pil.save(str(out_path))

                row["width"]             = w
                row["height"]            = h
                row["inference_time_ms"] = round(ms, 4)
                row["status"]            = "success"

                times_ms.append(ms)
                success += 1

            except Exception as exc:
                log.warning("Failed [%s]: %s", img_path.name, exc)
                failed += 1

            writer.writerow(row)

    # ------------------------------------------------------------------
    # Final statistics
    # ------------------------------------------------------------------
    avg_ms  = sum(times_ms) / len(times_ms) if times_ms else 0.0
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "total"   : total,
        "success" : success,
        "failed"  : failed,
        "avg_ms"  : avg_ms,
        "avg_fps" : avg_fps,
        "csv_path": csv_path,
    }


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_enhancement.py",
        description="DrishtiEnhance V1 — Production Inference Script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Single image\n"
            "  python run_enhancement.py --input photo.jpg\n"
            "  python run_enhancement.py --input photo.jpg --output outputs/enhancement/ --benchmark\n"
            "\n"
            "  # Batch mode (directory)\n"
            "  python run_enhancement.py --input data/FoggyDriving/images --output outputs/drishtienhance\n"
        ),
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        type=str,
        help="Path to input image (.png / .jpg / .jpeg) OR a directory for batch mode.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output directory for generated images",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark (speed test) on single images",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="checkpoints/drishtienhance/best.pt",
        help="Path to trained weights (default: checkpoints/drishtienhance/best.pt)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    SEPARATOR = "=" * 56

    # -----------------------------------------------------------------------
    # Device selection
    # -----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print(SEPARATOR)
    print("  DrishtiEnhance V1 — Production Inference")
    print(SEPARATOR)
    print(f"  Device      : {device}")

    input_path = Path(args.input)

    # -----------------------------------------------------------------------
    # BATCH MODE — input is a directory
    # -----------------------------------------------------------------------
    if input_path.is_dir():
        output_dir = Path(args.output) if args.output else BATCH_OUTPUT_DIR

        print(f"  Mode        : Batch")
        print(f"  Input dir   : {input_path.resolve()}")
        print(f"  Output dir  : {output_dir.resolve()}")
        print()

        # Load model once — reused for every image
        model = load_model(device, args.weights)

        stats = process_batch(input_path, output_dir, model, device)

        print()
        print(SEPARATOR)
        print("  BATCH COMPLETE")
        print(SEPARATOR)
        print(f"  Total images      : {stats['total']}")
        print(f"  Successful        : {stats['success']}")
        print(f"  Failed            : {stats['failed']}")
        print(f"  Avg inference     : {stats['avg_ms']:.2f} ms/image")
        print(f"  Avg FPS           : {stats['avg_fps']:.1f}")
        print(f"  CSV summary       : {stats['csv_path']}")
        print(SEPARATOR)
        print()

    # -----------------------------------------------------------------------
    # SINGLE-IMAGE MODE — input is a file
    # -----------------------------------------------------------------------
    else:
        output_dir = Path(args.output) if args.output else DEFAULT_OUTPUT_DIR
        image_path = input_path

        print(f"  Mode        : Single image")

        # Load model
        model = load_model(device, args.weights)

        # 2. Load image
        original_pil = load_image(image_path)
        w, h = original_pil.size
        print(f"  Image size  : {w} x {h} px")

        # 3. Preprocess
        input_tensor = preprocess(original_pil, device)

        # 4. Enhance
        output_tensor, elapsed_ms = enhance(model, input_tensor)

        # 5. Postprocess
        enhanced_pil = postprocess(output_tensor)

        # 6. Save
        saved_paths = save_output(original_pil, enhanced_pil, output_dir)

        # 7. Create comparison (3-panel: Original | Difference Heatmap | Enhanced)
        comp_path = create_comparison(
            original_pil,
            enhanced_pil,
            output_dir,
            input_tensor=input_tensor,
            output_tensor=output_tensor,
        )

        # -----------------------------------------------------------------------
        # Print summary
        # -----------------------------------------------------------------------
        print(f"  Inference   : {elapsed_ms:.2f} ms")
        print(f"  Output dir  : {output_dir.resolve()}")
        print(f"  Original    : {saved_paths['original']}")
        print(f"  Enhanced    : {saved_paths['enhanced']}")
        print(f"  Comparison  : {comp_path}")

        # -----------------------------------------------------------------------
        # Optional benchmark
        # -----------------------------------------------------------------------
        if args.benchmark:
            stats = benchmark(model, input_tensor)
            print()
            print(f"  [Benchmark — 50 passes]")
            print(f"  Avg time    : {stats['avg_ms']:.2f} ms/image")
            print(f"  FPS         : {stats['fps']:.1f}")

        print(SEPARATOR)
        print()
