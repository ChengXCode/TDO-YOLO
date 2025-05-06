from ultralytics import YOLO

model = YOLO("../TDO-YOLO.yaml")

model.train(
            data="../RSOD.yaml",
            # data="../DIOR.yaml",
            optimizer="AdamW",
            epochs=400,
            iflrAuto=True,
            lr0 = 0.001,
            patience=100,
            imgsz=640,
            batch=32,
            device=0
            )

