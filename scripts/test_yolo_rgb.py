import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
img_path = 'data/FoggyDriving/images/public_20161213_082426_leftImg8bit.png'

print("--- Test 1: File Path ---")
res1 = model.predict(img_path, conf=0.25, verbose=False)[0]
print(f"Detections: {len(res1.boxes)}")

print("\n--- Test 2: CV2 Imread (BGR) ---")
img_bgr = cv2.imread(img_path)
res2 = model.predict(img_bgr, conf=0.25, verbose=False)[0]
print(f"Detections: {len(res2.boxes)}")

print("\n--- Test 3: Converted to RGB ---")
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
res3 = model.predict(img_rgb, conf=0.25, verbose=False)[0]
print(f"Detections: {len(res3.boxes)}")
