from ultralytics import YOLO
from pathlib import Path
import cv2

# Load the trained model
model = YOLO(r"C:\Users\shriy\PycharmProjects\Drone_detection\runs\detect\train9\weights\best.pt")  # Update path if needed

# Path to your test image
SOURCE = r"C:\Users\shriy\PycharmProjects\Drone_detection\Images\droneImage.png"

# Run prediction
results = model.predict(source=SOURCE, save=True, show=False)

# Path to the saved output image
result_img_path = Path("runs/detect/predict") / Path(SOURCE).name

# Load and display result using OpenCV
img = cv2.imread(str(result_img_path))
cv2.imshow("Drone Detection Result", img)
cv2.waitKey(0)  # Wait until you close window
cv2.destroyAllWindows()
