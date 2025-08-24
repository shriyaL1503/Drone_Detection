import os
from PIL import Image

folder = r"C:\Users\shriy\PycharmProjects\Drone_detection\dataset\Drone.v1i.yolov8\train\images"

for filename in os.listdir(folder):
    if filename.endswith(".jpg"):
        path = os.path.join(folder, filename)
        try:
            img = Image.open(path).convert("RGB")  # Ensure it's in RGB mode
            img.save(path)  # Overwrite with a clean jpg
            print(f"Fixed: {filename}")
        except Exception as e:
            print(f"Error with {filename}: {e}")
