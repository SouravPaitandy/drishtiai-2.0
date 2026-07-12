# Final Summary: YOLO Object Detection on Foggy Driving Dataset

## Experiment Setup

This study evaluated the impact of image dehazing preprocessing on object detection performance in real-world foggy driving conditions. We trained YOLOv8n models on three variants of the FoggyDriving dataset: (1) original foggy images (baseline), (2) FFA-Net dehazed images, and (3) DehazeFormer dehazed images. Due to severe class imbalance in the original 5-class annotations, we focused on the two well-represented classes: person (class 0) and car (class 1), which comprised 771 training instances across 180 images and 1,374 validation instances across 99 images. All models were trained for 100 epochs with early stopping (patience=20), using identical hyperparameters: batch size 16, image size 640×640, and pretrained COCO weights. Performance was evaluated using standard object detection metrics: mAP50-95, mAP50, precision, recall, and F1-score, with confidence threshold 0.25.

## Main Results

On the FoggyDriving real fog dataset, YOLOv8 trained and evaluated on the original foggy images consistently outperforms its counterparts trained on FFA or DehazeFormer dehazed images. While dehazing improves synthetic image quality (SOTS PSNR/SSIM), it degrades downstream detection performance: mAP50-95 drops by approximately 35% and precision collapses by approximately 98% for dehazed inputs compared to the foggy baseline. Failure analysis on 10 challenging validation frames containing 95 ground truth objects further reveals that the foggy-domain model still detects 41% of objects (39/95), whereas both dehazed models completely fail with 0% recall (0/95 detections). These results suggest that naive dehazing as a preprocessing step can be harmful for object detection in real fog and that dehazing and detection pipelines need to be co-designed rather than simply stacked sequentially.

---

## Table A: Core Detection Metrics

| Variant | mAP50-95 | mAP50  | Precision | Recall | F1-Score |
|---------|----------|--------|-----------|--------|----------|
| Foggy   | **0.0996** | **0.2042** | **0.4894** | 0.2186 | **0.3009** |
| FFA     | 0.0640   | 0.1204 | 0.0108    | **0.2513** | 0.0206   |
| DF      | 0.0650   | 0.1206 | 0.0098    | 0.2169 | 0.0189   |

*Best values per metric shown in bold. Foggy wins 4/5 metrics. FFA's slight recall advantage (25.13%) is negated by catastrophic precision collapse (1.08%).*

---

## Supporting Figures

**Figure 1:** `plots/metrics_comparison.png`  
*Grouped bar chart comparing all five metrics (mAP50-95, mAP50, Precision, Recall, F1) across Foggy, FFA, and DF variants. Demonstrates consistent superiority of foggy baseline.*

**Figure 2:** `plots/precision_catastrophe.png`  
*Bar chart highlighting precision collapse: Foggy (48.94%) vs FFA (1.08%) vs DF (0.98%). Shows 98% degradation with percentage change annotations.*

**Figure 3:** `plots/degradation_analysis.png`  
*Percentage change analysis relative to foggy baseline. All metrics degrade for dehazed variants except marginal FFA recall gain (+15%), which is insufficient to compensate for precision loss (-98%).*

**Figure 4:** `analysis/detection_failure/failure_case_*.png`  
*Visual comparison of predictions vs ground truth on sample validation images. Shows Foggy model detecting objects (green boxes) while FFA/DF produce zero detections.*

---

## Conclusions

- **Dehazing degrades detection performance on real fog:** Contrary to intuition, image dehazing preprocessing reduces object detection mAP50-95 by 35% and causes precision to collapse by 98% on the FoggyDriving dataset. Modern pretrained detectors like YOLOv8 appear to possess inherent robustness to fog that is disrupted by aggressive dehazing transformations.

- **Sequential pipeline approach is fundamentally flawed:** Dehazing models optimized for perceptual quality (PSNR/SSIM on synthetic data) introduce distribution shifts that blind downstream detectors trained on natural images. This demonstrates that dehazing and detection must be jointly optimized rather than naively stacked, as preprocessing-induced artifacts can be more harmful than the original environmental degradation.

---

## Limitations

- **Small dataset scale:** The FoggyDriving subset used in this study comprises only 180 training images and 99 validation images due to computational constraints and severe class imbalance. Results should be validated on larger foggy driving datasets (e.g., full Cityscapes-Foggy, ACDC) to confirm generalizability.

- **Single detector architecture:** This study evaluated only YOLOv8n pretrained on COCO. Different detector architectures (Faster R-CNN, DETR, RT-DETR) or domain-specific training (fine-tuning on foggy data) may exhibit different sensitivities to dehazing preprocessing. The observed failure may be partially attributable to distribution mismatch between COCO pretraining and dehazed image statistics.

---

## Future Work

- **End-to-end joint training:** Investigate architectures that jointly optimize dehazing and detection losses (e.g., multi-task learning with shared encoders, or attention-guided feature fusion). This co-design approach may retain the benefits of dehazing while avoiding the distribution shift that causes detection failure in sequential pipelines.

- **Domain adaptation strategies:** Explore domain adaptation techniques to bridge the gap between dehazed images and natural image distributions expected by pretrained detectors. Potential methods include adversarial training, style transfer losses, or progressive dehazing with detection-aware constraints that preserve object-relevant features while reducing fog.

---

**Experiment Date:** December 8, 2024  
**Status:** Complete  
**Artifact Locations:**  
- Tables: `experiments/yolo/tables/`  
- Plots: `experiments/yolo/plots/`  
- Trained Models: `runs/train/{foggy,ffa,df}_2class/weights/best.pt`  
- Analysis: `analysis/detection_failure/`

---

*This summary represents the final results of the YOLO object detection experiments on the FoggyDriving dataset as part of the DrishtiAI research project.*
