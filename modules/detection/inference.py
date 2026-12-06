import time

import numpy as np
from PIL import Image
from ultralytics import YOLO


_models = {}


def load_detector(weight_path):
    weight_path = str(weight_path)
    if weight_path not in _models:
        _models.clear()
        model = YOLO(weight_path)
        model.to("cpu")
        _models[weight_path] = model
    return _models[weight_path]


def detect_image(model, pil_image, confidence=0.25, iou=0.45, img_size=640, classes=None):
    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    start = time.perf_counter()
    with __import__("torch").inference_mode():
        results = model.predict(source=rgb, conf=float(confidence), iou=float(iou),
                                imgsz=int(img_size), classes=classes, device="cpu", verbose=False)
    elapsed_ms = (time.perf_counter() - start) * 1000

    if not results:
        return rgb.copy(), [], elapsed_ms

    result = results[0]
    names = result.names
    detections = []
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            confidence_value = float(box.conf[0].detach().cpu().item())
            class_id = int(box.cls[0].detach().cpu().item())
            detections.append({
                "Class": names[class_id],
                "Confidence": confidence_value,
                "Confidence %": round(confidence_value * 100, 2),
                "x1": round(xyxy[0], 1),
                "y1": round(xyxy[1], 1),
                "x2": round(xyxy[2], 1),
                "y2": round(xyxy[3], 1),
            })

    annotated = result.plot(line_width=2)
    annotated = Image.fromarray(np.asarray(annotated, dtype=np.uint8)[:, :, ::-1])
    return np.asarray(annotated.convert("RGB"), dtype=np.uint8), detections, elapsed_ms
