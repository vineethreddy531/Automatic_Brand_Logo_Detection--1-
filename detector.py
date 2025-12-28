import os
import cv2
from ultralytics import YOLO
from datetime import datetime

os.makedirs("outputs/predictions", exist_ok=True)
os.makedirs("outputs/temp", exist_ok=True)
os.makedirs("outputs/logs", exist_ok=True)

model = YOLO("model/best.pt")

def detect_logos(image_path):
    try:
        results = model(image_path)[0]
        img = cv2.imread(image_path)
        detections = []

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            detections.append({"label": label, "confidence": round(conf, 3)})

            cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(img, f"{label} {conf:.2f}", (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        out_name = f"detected_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        out_path = os.path.join("outputs/predictions", out_name)
        cv2.imwrite(out_path, img)

        with open("outputs/logs/detections.txt", "a") as f:
            f.write(f"{out_name}: {detections}\n")

        return detections, out_path, None
    except Exception as e:
        return None, None, str(e)
