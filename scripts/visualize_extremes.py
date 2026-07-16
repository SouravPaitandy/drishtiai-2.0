import pandas as pd
from pathlib import Path
from PIL import Image
import sys

# Add project root to sys.path so we can import yolo_wrapper
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_INTEGRATION_DIR = _PROJECT_ROOT / "integration"
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_INTEGRATION_DIR))

from yolo_wrapper import load_model as load_yolo_model
from evaluation.evaluator import CONF_THRESH, IOU_THRESH

def find_image_path(filename: str, search_dir: Path) -> Path:
    matches = list(search_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} in {search_dir}")
    return matches[0]

def create_comparison_image(img_foggy, img_drishti, title_foggy="Original Foggy", title_drishti="DrishtiEnhance"):
    # Combine side-by-side
    w1, h1 = img_foggy.size
    w2, h2 = img_drishti.size
    
    # Ensure same height
    target_h = max(h1, h2)
    new_w1 = int(w1 * (target_h / h1))
    new_w2 = int(w2 * (target_h / h2))
    
    img_foggy = img_foggy.resize((new_w1, target_h), Image.Resampling.LANCZOS)
    img_drishti = img_drishti.resize((new_w2, target_h), Image.Resampling.LANCZOS)
    
    combined = Image.new('RGB', (new_w1 + new_w2, target_h))
    combined.paste(img_foggy, (0, 0))
    combined.paste(img_drishti, (new_w1, 0))
    
    return combined

def visualize_boxes():
    imp_csv = Path("analysis/csv/top_improvements.csv")
    fail_csv = Path("analysis/csv/top_failures.csv")
    
    if not imp_csv.exists() or not fail_csv.exists():
        print("Required CSVs not found.")
        return
        
    df_imp = pd.read_csv(imp_csv)
    df_fail = pd.read_csv(fail_csv)
    
    out_dir = Path("analysis/visualizations")
    imp_out_dir = out_dir / "improvements"
    fail_out_dir = out_dir / "failures"
    imp_out_dir.mkdir(parents=True, exist_ok=True)
    fail_out_dir.mkdir(parents=True, exist_ok=True)
    
    foggy_base_dir = Path("data/FoggyDriving/images")
    drishti_base_dir = Path("outputs/drishtienhance")
    
    print("Loading YOLO model...")
    yolo = load_yolo_model("yolov8n.pt")
    
    def process_subset(df, subset_name, out_folder):
        print(f"\nProcessing {subset_name}...")
        for idx, row in df.iterrows():
            fname = row['Filename']
            print(f"  Visualizing {fname}")
            try:
                foggy_path = find_image_path(fname, foggy_base_dir)
                drishti_path = find_image_path(fname, drishti_base_dir)
                
                # Run YOLO - ultralytics handles images directly
                res_foggy = yolo(str(foggy_path), conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)[0]
                res_drishti = yolo(str(drishti_path), conf=CONF_THRESH, iou=IOU_THRESH, verbose=False)[0]
                
                # Plot returns BGR numpy array
                img_f = Image.fromarray(res_foggy.plot()[..., ::-1])
                img_d = Image.fromarray(res_drishti.plot()[..., ::-1])
                
                combined = create_comparison_image(img_f, img_d)
                
                # Add text annotations about counts
                from PIL import ImageDraw, ImageFont
                draw = ImageDraw.Draw(combined)
                
                # Try to use a basic font, fallback to default
                try:
                    font = ImageFont.truetype("arial.ttf", 24)
                except:
                    font = ImageFont.load_default()
                    
                foggy_txt = f"Foggy (CSV Detections: {row['Foggy_Count']})"
                drishti_txt = f"DrishtiEnhance (CSV Detections: {row['DrishtiEnhance_Count']})"
                
                # Text backgrounds for visibility
                draw.rectangle([(10, 10), (450, 45)], fill="black")
                draw.rectangle([(img_f.width + 10, 10), (img_f.width + 480, 45)], fill="black")
                
                draw.text((20, 15), foggy_txt, fill="white", font=font)
                draw.text((img_f.width + 20, 15), drishti_txt, fill="white", font=font)
                
                out_path = out_folder / f"{idx+1:02d}_{fname}"
                combined.save(out_path)
                
            except Exception as e:
                print(f"  -> Error processing {fname}: {e}")

    process_subset(df_imp, "Top Improvements", imp_out_dir)
    process_subset(df_fail, "Top Failures", fail_out_dir)
    
    print("\nVisualizations successfully generated in analysis/visualizations/")

if __name__ == "__main__":
    visualize_boxes()
