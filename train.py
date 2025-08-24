from ultralytics import YOLO

# Load a YOLOv8 model (here we use yolov8n for faster training, you can change to yolov8s, yolov8m, etc.)
model = YOLO("yolov8n.pt")  # Pre-trained YOLOv8 model

# Train the model
model.train(
    data=r"C:\Users\shriy\PycharmProjects\Drone_detection\dataset\droneDetection.v1-roboflow-instant-1--eval-.yolov8\data.yaml",  # <-- updated path
    epochs=50,
    imgsz=640,
    batch=8
)


