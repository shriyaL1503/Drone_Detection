from PIL import Image
import os

# ✅ UPDATE this path to your actual images folder
folder_path = r"C:\Users\shriy\PycharmProjects\Drone_detection\dataset\Drone.v1i.yolov8\train\images"

# Loop through files in the folder
for filename in os.listdir(folder_path):
    if filename.endswith((".jpeg", ".png")):
        image_path = os.path.join(folder_path, filename)
        img = Image.open(image_path).convert("RGB")

        new_filename = os.path.splitext(filename)[0] + ".jpg"
        new_path = os.path.join(folder_path, new_filename)
        img.save(new_path, "JPEG")

        os.remove(image_path)  # Optional: delete original file

print("✅ All images converted to .jpg")
