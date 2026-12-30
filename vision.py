"""Latency benchmark for YOLO variants (damaged-package detection). NOT run yet.
Needs: pip install ultralytics, and a labelled damage dataset. COCO weights have no 'damaged' class.
Usage: python vision.py damage.yaml"""
import sys
from ultralytics import YOLO

for name in ("yolov8n.pt", "yolov8s.pt", "yolov8m.pt"):
    model = YOLO(name)
    model.train(data=sys.argv[1], epochs=50, imgsz=640)
    m = model.val()
    print(name, "mAP50", m.box.map50, "ms/image", m.speed["inference"])
