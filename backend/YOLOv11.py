from ultralytics import YOLO

def build_yolo_model():
    return YOLO("models/yolo11s.pt")
     

if __name__ == "__main__":
     model = build_yolo_model()
     results = model.train(
             data="data/data.yaml",
             epochs=100,
             imgsz=1024,
             batch=32,
             project="models/yolo",
             name="yolo11s"
         )