from typing import Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO


class Detector:
    CLASS_NAMES = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    
    def __init__(
        self,
        model_path: str = "models/player_detection_yolov8.pt",
        confidence_threshold: float = 0.4,
        batch_size: int = 20,
        device: str = "cuda"
    ):
        self.model = YOLO(model_path)
        self.model.to(device)
        self.confidence_threshold = confidence_threshold
        self.batch_size = batch_size
        self.device = device
        
    def detect(self, frames: List[np.ndarray]) -> List[Dict]:
        all_detections = []
        for i in range(0, len(frames), self.batch_size):
            batch = frames[i:i + self.batch_size]
            batch_results = self.model.predict(batch, conf=self.confidence_threshold, verbose=False)
            for result in batch_results:
                frame_detections = self._parse_results(result)
                all_detections.append(frame_detections)
        return all_detections
    
    def detect_single(self, frame: np.ndarray) -> Dict:
        results = self.model.predict(frame, conf=self.confidence_threshold, verbose=False)
        return self._parse_results(results[0])
    
    def _parse_results(self, result) -> Dict:
        detections = {"players": {}, "goalkeepers": {}, "referees": {}, "ball": {}}
        boxes = result.boxes
        
        if boxes is None or len(boxes) == 0:
            return detections
        
        player_id = 1
        referee_id = 1
        
        for i, box in enumerate(boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            bbox = box.xyxy[0].cpu().numpy()
            
            detection_info = {
                "bbox": tuple(bbox),
                "confidence": conf,
                "center": self._get_center(bbox),
                "foot_position": self._get_foot_position(bbox)
            }
            
            if cls == 0:
                detections["players"][player_id] = detection_info
                player_id += 1
            elif cls == 1:
                detections["goalkeepers"][player_id] = detection_info
                player_id += 1
            elif cls == 2:
                detections["referees"][referee_id] = detection_info
                referee_id += 1
            elif cls == 3:
                detections["ball"][1] = detection_info
                
        return detections
    
    def _get_center(self, bbox: Tuple) -> Tuple[float, float]:
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    
    def _get_foot_position(self, bbox: Tuple) -> Tuple[float, float]:
        return ((bbox[0] + bbox[2]) / 2, bbox[3])
