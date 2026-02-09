# Place YOLO model weights here

Download pre-trained models:
- Player detection: `yolov8x.pt` or custom trained
- Ball detection: Custom trained model

Example:
```bash
# Download YOLOv8 model
pip install ultralytics
yolo export model=yolov8x.pt format=onnx
```

Files to place here:
- `player_detection_yolov8.pt`
- `ball_detection.pt` (optional)
