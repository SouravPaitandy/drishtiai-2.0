# Previous Baseline Results

This directory contains pre-computed evaluation results imported from the previous `VisionClearAI` project. 

Because running full dataset evaluations (especially for heavy models like `FFA-Net`) is computationally expensive and redundant, we use these stored results as our immutable benchmarks for `DrishtiAI 2.0`. 

## Contents

- **`SOTS/sots_compare.csv`**: Image quality metrics (PSNR, SSIM) for `AOD-Net` and `FFA-Net` evaluated on the synthetic SOTS dataset.
- **`YOLO/foggy_yolo_summary.csv`**: Object detection metrics (mAP, Precision, Recall) across Original, `FFA-Net`, and `DehazeFormer` variants on the FoggyDriving dataset.
- **`YOLO/FINAL_SUMMARY.md`**: The previous project's detailed research conclusion, demonstrating that naive sequential dehazing degrades object detection precision by ~98%.
- **`analysis/`**: Contains key graphical plots visualizing the performance drops of the sequential models.

## Usage

When benchmarking the new `DrishtiEnhance` model on full datasets, you only need to run inference for `DrishtiEnhance`. The metrics for the other baseline architectures can be parsed directly from these files and merged into your final evaluation reports.
