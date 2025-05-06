from ultralytics import YOLO
model = YOLO(
    "../model.pt")
results = model.val(
    split='test',
    data="../RSOD.yaml",
    # data="../DIOR.yaml",
    imgsz=640,
    batch=32,
    device=0
    )
