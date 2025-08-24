from ultralytics import YOLO
import cv2
from pathlib import Path
import time
import os

# ✅ Load trained model
model = YOLO(r"C:\Users\shriy\PycharmProjects\Drone_detection\runs\detect\train9\weights\best.pt")

# ✅ Input image path (ensure file exists)
SOURCE = r"C:\Users\shriy\PycharmProjects\Drone_detection\dataset\droneDetection.v1-roboflow-instant-1--eval-.yolov8\test\images\frame11_png.rf.9b8ed3d2270d3f536b62b1a1f020ac38.jpg"

# ✅ Predict
results = model.predict(source=SOURCE, save=True, show=False)

# ⏱️ Optional wait to ensure file is written
time.sleep(1)

# ✅ Path to saved image
result_img_path = Path("runs/detect/predict") / Path(SOURCE).name

# ✅ Show if exists
if result_img_path.exists():
    img = cv2.imread(str(result_img_path))
    cv2.imshow("Drone Detection Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"[ERROR] Output image not found at: {result_img_path}")
