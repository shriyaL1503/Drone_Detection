from ultralytics import YOLO
from pathlib import Path
import cv2

# 1) Path to your trained model weights
WEIGHTS = r"runs\detect\train9\weights\best.pt"

# 2) Path to your chosen image
SOURCE = r"C:\Users\shriy\PycharmProjects\Drone_detection\dataset\Drone.v1i.yolov8\test\images\3images_jpeg.rf.b9be3175fa471e974444f7d5f81de4cc.jpg"  # change this to your image path

# 3) Load model
model = YOLO(WEIGHTS)

# 4) Run prediction
results = model.predict(
    source=SOURCE,
    imgsz=1280,
    conf=0.25,
    iou=0.45,
    show=False,      # we will manually show later
    save=True,
    project="runs/detect",
    name="custom_predict",
    exist_ok=True
)

# 5) Open the saved result and keep it on screen
result_img_path = Path("runs/detect/custom_predict") / Path(SOURCE).name
img = cv2.imread(str(result_img_path))
cv2.imshow("Result", img)
cv2.waitKey(0)  # waits until you press any key
cv2.destroyAllWindows()
