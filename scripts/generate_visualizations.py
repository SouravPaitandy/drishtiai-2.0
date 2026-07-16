import os
import sys
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import cv2

def plot_boxes_for_csv(csv_path, output_dir, model, dataset_name):
    if not os.path.exists(csv_path):
        print(f"Skipping {csv_path}, not found.")
        return
        
    df = pd.read_csv(csv_path)
    # df has columns like filename, Foggy Count, DrishtiEnhance Count
    base_dir = Path("d:/All Dev Projects/VisionClearAI/DrishtiAI2")
    
    os.makedirs(output_dir, exist_ok=True)
    
    count = 0
    for idx, row in df.iterrows():
        fname = row["fname"]
        # Find the image
        img_path = None
        if dataset_name == "DrishtiEnhance":
            img_path = base_dir / "outputs/drishtienhance" / fname
        elif dataset_name == "Foggy":
            img_path = base_dir / "data/FoggyDriving/images" / fname
        
        if img_path and img_path.exists():
            # Run YOLO
            res = model.predict(str(img_path), conf=0.25, iou=0.45, verbose=False)
            plotted = res[0].plot()
            out_path = Path(output_dir) / f"{count+1:02d}_{fname}"
            cv2.imwrite(str(out_path), plotted)
            count += 1
        else:
            print(f"Could not find {fname} for {dataset_name}")
            
        if count >= 10:
            break

def main():
    base_dir = Path("d:/All Dev Projects/VisionClearAI/DrishtiAI2")
    model = YOLO("yolov8n.pt")
    
    # 1. Improvements (We want to see the DrishtiEnhance version bounding boxes)
    print("Generating pure bounding boxes for top improvements (DrishtiEnhance images)...")
    plot_boxes_for_csv(
        base_dir / "analysis/csv/top_improvements.csv", 
        base_dir / "analysis/visualizations/improvements", 
        model, 
        "DrishtiEnhance"
    )
    
    # We might also want to see the original Foggy version for comparison, let's put them in a subdirectory
    print("Generating pure bounding boxes for top improvements (Foggy Baseline)...")
    plot_boxes_for_csv(
        base_dir / "analysis/csv/top_improvements.csv", 
        base_dir / "analysis/visualizations/improvements/foggy_baseline", 
        model, 
        "Foggy"
    )
    
    # 2. Failures (We want to see the DrishtiEnhance version bounding boxes)
    print("Generating pure bounding boxes for top failures (DrishtiEnhance images)...")
    plot_boxes_for_csv(
        base_dir / "analysis/csv/top_failures.csv", 
        base_dir / "analysis/visualizations/failures", 
        model, 
        "DrishtiEnhance"
    )
    
    # And Foggy baseline for comparison
    print("Generating pure bounding boxes for top failures (Foggy Baseline)...")
    plot_boxes_for_csv(
        base_dir / "analysis/csv/top_failures.csv", 
        base_dir / "analysis/visualizations/failures/foggy_baseline", 
        model, 
        "Foggy"
    )

if __name__ == "__main__":
    main()
