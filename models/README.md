# Trained model

| Item | Value |
|---|---|
| Architecture | YOLOv8n-seg (Ultralytics), fine-tuned from COCO-pretrained `yolov8n-seg.pt` |
| File | `best.pt` (7.0 MB, in this folder) |
| Parameters / compute | 3,386,095 (fused), 11.9 GFLOPs |
| Classes (index order) | 0 divider-line, 1 dotted-line, 2 double-line, 3 road-sign-line, 4 solid-line |
| Training | 80 epochs, batch 16, imgsz 640, AdamW (auto, lr 0.001111), seed 0, Tesla T4 (Colab), ~0.52 h |
| ONNX export (optional) | `best.onnx`, 13.2 MB: [add link if you upload it] |

## Load and use
```python
from ultralytics import YOLO
model = YOLO("models/best.pt")
result = model.predict("image.jpg", imgsz=640, conf=0.35)[0]
print(model.names)          # {0: 'divider-line', 1: 'dotted-line', ...}
```
Or run the full demo: see the main README.
