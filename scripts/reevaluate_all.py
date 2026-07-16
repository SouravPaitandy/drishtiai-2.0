import pandas as pd
from pathlib import Path
from ultralytics import YOLO

def find_match(original_path, target_dir, suffixes):
    """Find matching image in target directory considering possible suffixes."""
    stem = original_path.stem
    ext = original_path.suffix
    
    # Try exact match first
    candidate = target_dir / original_path.name
    if candidate.exists():
        return candidate
        
    # Try suffixes
    for suffix in suffixes:
        candidate = target_dir / f"{stem}{suffix}{ext}"
        if candidate.exists():
            return candidate
            
    return None

def summarize(result):
    """Extract detection count and average confidence."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return 0, 0.0
    confs = [float(b.conf.cpu()) for b in boxes]
    return len(confs), sum(confs)/len(confs)

def main():
    print("=" * 70)
    print("Re-evaluating ALL images (Foggy, FFA, DF, DrishtiEnhance) with YOLOv8")
    print("Passing file paths directly to bypass NumPy color-space bugs.")
    print("=" * 70)
    
    base_dir = Path("d:/All Dev Projects/VisionClearAI/DrishtiAI2")
    dir_foggy = base_dir / "data/FoggyDriving/images"
    dir_ffa = base_dir / "data/FoggyDriving/dehazed_ffa"
    dir_df = base_dir / "data/FoggyDriving/dehazed_df"
    dir_drishti = base_dir / "outputs/enhanced"
    
    out_csv = base_dir / "outputs/csv/final_yolo_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    
    model = YOLO("yolov8n.pt")
    CONF_THRESH = 0.25
    IOU_THRESH = 0.45
    
    # Gather all foggy images
    extensions = ['*.png', '*.jpg', '*.jpeg']
    img_paths = []
    for ext in extensions:
        img_paths.extend(list(dir_foggy.glob(ext)))
    
    # Remove duplicates because windows is case insensitive
    img_paths = list(set(img_paths))
    img_paths.sort()
    
    print(f"Found {len(img_paths)} FoggyDriving images")
    
    results = []
    
    for i, path_foggy in enumerate(img_paths, 1):
        print(f"Processing [{i}/{len(img_paths)}]: {path_foggy.name}")
        
        # Foggy
        res_foggy = model.predict(str(path_foggy), conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)[0]
        cnt_f, conf_f = summarize(res_foggy)
        
        # FFA
        path_ffa = find_match(path_foggy, dir_ffa, ["_FFA", "_ffa"])
        if path_ffa:
            res_ffa = model.predict(str(path_ffa), conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)[0]
            cnt_ffa, conf_ffa = summarize(res_ffa)
        else:
            cnt_ffa, conf_ffa = None, None
            
        # DF
        path_df = find_match(path_foggy, dir_df, ["_df"])
        if path_df:
            res_df = model.predict(str(path_df), conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)[0]
            cnt_df, conf_df = summarize(res_df)
        else:
            cnt_df, conf_df = None, None
            
        results.append({
            "fname": path_foggy.name,
            "cnt_foggy": cnt_f,
            "conf_foggy": conf_f,
            "cnt_ffa": cnt_ffa,
            "conf_ffa": conf_ffa,
            "cnt_df": cnt_df,
            "conf_df": conf_df
        })
        
    df = pd.DataFrame(results)
    
    # We only want to keep rows where we have all 3 versions available for fair comparison
    df_clean = df.dropna(subset=['cnt_ffa', 'cnt_df'])
    
    out_csv = base_dir / "outputs/csv/foggy_yolo_summary.csv"
    df_clean.to_csv(out_csv, index=False)
    
    print(f"\nSaved fair comparison of {len(df_clean)} images to: {out_csv.relative_to(base_dir)}")
    
if __name__ == "__main__":
    main()
