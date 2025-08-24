from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO(r"C:\Users\shriy\PycharmProjects\Drone_detection\runs\detect\train9\weights\best.pt")

# Path to the video you want to test
video_path = r"C:\Users\shriy\PycharmProjects\Drone_detection\video\DRONE3.mp4"

# Run prediction with streaming enabled
results = model.predict(source=video_path, stream=True)

# Define class name you're interested in
target_class = "drone"

# Loop over frames in the video
for r in results:
    frame = r.orig_img.copy()

    # Draw only 'drone' detections with label
    for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
        class_id = int(cls.item())
        confidence = float(conf.item())
        label = model.names[class_id]

        if label == target_class and confidence > 0.85:  # Only show strong predictions

            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Show the video frame
    cv2.imshow("Drone Detection on Video", frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
