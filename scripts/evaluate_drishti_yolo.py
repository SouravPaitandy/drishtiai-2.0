"""
scripts/evaluate_drishti_yolo.py
==================================
TASK 007 — DrishtiEnhance YOLO evaluation extension.
Project : DrishtiAI2 (successor to VisionClearAI / DrishtiAI)

Purpose
-------
Integrate DrishtiEnhance into the YOLO evaluation pipeline that was
validated in Semester 7.  This script does NOT rewrite the previous
pipeline; it reuses the same:

  - YOLO model identifier (yolov8n.pt by default)
  - Confidence threshold  (CONF_THRESH = 0.25)
  - IoU threshold         (IOU_THRESH  = 0.45)
  - Detection helper      (_detect_timed from evaluator.py)
  - CSV column convention (fname, cnt_<method>, conf_<method>)

The only addition is iterating over outputs/drishtienhance/ instead
of running each model on-the-fly.

Output
------
  outputs/csv/drishtienhance_yolo_summary.csv

  Columns:
    fname            — image filename
    cnt_drishti      — YOLO detection count on the DrishtiEnhance output
    conf_drishti     — mean YOLO confidence on the DrishtiEnhance output
    detect_ms        — YOLO inference wall-clock time (milliseconds)

  This format mirrors the per-method columns in foggy_yolo_summary.csv
  from the Semester 7 project, enabling direct side-by-side comparison.

Usage
-----
    # Default: process outputs/drishtienhance/ → outputs/csv/
    python scripts/evaluate_drishti_yolo.py

    # Custom paths
    python scripts/evaluate_drishti_yolo.py \\
        --enhanced_dir outputs/drishtienhance \\
        --output_csv   outputs/csv/drishtienhance_yolo_summary.csv \\
        --yolo         yolov8n.pt

Acceptance Criteria
-------------------
    Running this script produces YOLO detection results for DrishtiEnhance
    using identical evaluation settings to the Foggy / FFA / DehazeFormer
    evaluations carried out in Semester 7.
"""

import argparse
import csv
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup — allows importing from project root and integration/
# ---------------------------------------------------------------------------
_PROJECT_ROOT    = Path(__file__).resolve().parents[1]
_INTEGRATION_DIR = _PROJECT_ROOT / "integration"

for _p in (_PROJECT_ROOT, str(_INTEGRATION_DIR)):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

# Reuse the validated YOLO wrapper (identical to Semester 7 pipeline)
from yolo_wrapper import load_model as load_yolo_model, predict, eval_mode  # noqa: E402

# Reuse the validated detection thresholds from evaluator.py (no copy-paste)
from evaluation.evaluator import CONF_THRESH, IOU_THRESH, _detect_timed  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger("DrishtiEval")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DEFAULT_ENHANCED_DIR = _PROJECT_ROOT / "outputs" / "drishtienhance"
DEFAULT_OUTPUT_CSV   = _PROJECT_ROOT / "outputs" / "csv" / "drishtienhance_yolo_summary.csv"
DEFAULT_YOLO         = "yolov8n.pt"

# CSV columns — mirrors the column convention used in foggy_yolo_summary.csv
CSV_FIELDS = ["fname", "cnt_drishti", "conf_drishti", "detect_ms"]


# ===========================================================================
# Core batch detection function
# ===========================================================================

def run_batch_detection(
    enhanced_dir : Path,
    output_csv   : Path,
    yolo_model,
    device       : torch.device,
) -> dict:
    """
    Run YOLO detection on every enhanced image in *enhanced_dir* and write
    results to *output_csv*.

    Detection settings (CONF_THRESH, IOU_THRESH) are imported directly from
    evaluator.py and are therefore guaranteed to be identical to the Semester 7
    pipeline.

    Parameters
    ----------
    enhanced_dir : Path
        Directory containing DrishtiEnhance output images (recursive).
    output_csv : Path
        Destination CSV file path.
    yolo_model :
        Pre-loaded and eval-mode YOLO model.
    device : torch.device
        Compute device.

    Returns
    -------
    dict
        Summary statistics: total, success, failed, avg_ms, avg_fps.
    """
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable, **kwargs):  # type: ignore[misc]
            return iterable

    # ------------------------------------------------------------------
    # Discover enhanced images
    # ------------------------------------------------------------------
    image_paths = sorted(
        p for p in enhanced_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    total   = len(image_paths)
    success = 0
    failed  = 0
    times_ms: list[float] = []

    log.info("Found %d enhanced images under: %s", total, enhanced_dir)
    log.info("YOLO settings — conf=%.2f  iou=%.2f", CONF_THRESH, IOU_THRESH)
    log.info("Output CSV: %s", output_csv)

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for img_path in tqdm(image_paths, desc="Detecting (DrishtiEnhance)", unit="img"):
            row: dict = {
                "fname"       : img_path.name,
                "cnt_drishti" : 0,
                "conf_drishti": 0.0,
                "detect_ms"   : 0.0,
            }

            try:
                # Load the pre-enhanced image (identical to how Sem7 loaded
                # FFA/DF outputs before YOLO)
                pil_img   = Image.open(img_path).convert("RGB")

                # Convert to tensor — same preprocess used in evaluator.py
                import numpy as np
                arr    = np.array(pil_img, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

                # Run detection via the shared _detect_timed helper
                # (CONF_THRESH and IOU_THRESH are imported from evaluator.py)
                n_det, avg_conf, ms = _detect_timed(yolo_model, tensor)

                row["cnt_drishti"]  = n_det
                row["conf_drishti"] = round(avg_conf, 6)
                row["detect_ms"]    = round(ms, 4)

                times_ms.append(ms)
                success += 1

            except Exception as exc:
                log.warning("Failed [%s]: %s", img_path.name, exc)
                failed += 1

            writer.writerow(row)

    avg_ms  = sum(times_ms) / len(times_ms) if times_ms else 0.0
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "total"   : total,
        "success" : success,
        "failed"  : failed,
        "avg_ms"  : avg_ms,
        "avg_fps" : avg_fps,
        "csv_path": output_csv,
    }


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluate_drishti_yolo.py",
        description=(
            "TASK 007 — Run YOLO detection on DrishtiEnhance outputs "
            "using the same settings as the Semester 7 pipeline."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Default paths\n"
            "  python scripts/evaluate_drishti_yolo.py\n"
            "\n"
            "  # Custom paths\n"
            "  python scripts/evaluate_drishti_yolo.py \\\n"
            "      --enhanced_dir outputs/drishtienhance \\\n"
            "      --output_csv   outputs/csv/drishtienhance_yolo_summary.csv\n"
        ),
    )
    parser.add_argument(
        "--enhanced_dir",
        type=str,
        default=str(DEFAULT_ENHANCED_DIR),
        help=f"Directory of DrishtiEnhance outputs (default: {DEFAULT_ENHANCED_DIR})",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str(DEFAULT_OUTPUT_CSV),
        help=f"Path for the output CSV file (default: {DEFAULT_OUTPUT_CSV})",
    )
    parser.add_argument(
        "--yolo",
        type=str,
        default=DEFAULT_YOLO,
        help=f"YOLO model identifier (default: {DEFAULT_YOLO})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    SEPARATOR = "=" * 56

    print()
    print(SEPARATOR)
    print("  DrishtiAI2 — TASK 007: DrishtiEnhance YOLO Evaluation")
    print(SEPARATOR)

    # -----------------------------------------------------------------------
    # Device
    # -----------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device         : {device}")
    print(f"  CONF threshold : {CONF_THRESH}")
    print(f"  IOU  threshold : {IOU_THRESH}")
    print(f"  YOLO model     : {args.yolo}")
    print()

    enhanced_dir = Path(args.enhanced_dir)
    output_csv   = Path(args.output_csv)

    if not enhanced_dir.exists():
        print(f"  ERROR: Enhanced images directory not found: {enhanced_dir}")
        print(f"  Run batch enhancement first:")
        print(f"    python scripts/run_enhancement.py --input data/FoggyDriving/images")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Load YOLO once — exact same call as evaluator.py
    # -----------------------------------------------------------------------
    print("  Loading YOLO ...")
    yolo = load_yolo_model(args.yolo)
    eval_mode(yolo)
    print("  YOLO loaded.\n")

    # -----------------------------------------------------------------------
    # Run batch detection
    # -----------------------------------------------------------------------
    stats = run_batch_detection(enhanced_dir, output_csv, yolo, device)

    # -----------------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------------
    print()
    print(SEPARATOR)
    print("  DETECTION COMPLETE")
    print(SEPARATOR)
    print(f"  Total images      : {stats['total']}")
    print(f"  Successful        : {stats['success']}")
    print(f"  Failed            : {stats['failed']}")
    print(f"  Avg detect time   : {stats['avg_ms']:.2f} ms/image")
    print(f"  Avg FPS           : {stats['avg_fps']:.1f}")
    print(f"  CSV output        : {stats['csv_path']}")
    print(SEPARATOR)
    print()
