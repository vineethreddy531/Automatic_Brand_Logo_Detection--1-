from ultralytics import YOLO

def train():
    model = YOLO("yolov8n.pt")
    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        project="runs",
        name="logo_detection"
    )

if __name__ == "__main__":
    train()
