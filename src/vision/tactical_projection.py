from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2


class TacticalProjection:
    DEFAULT_PITCH_LENGTH = 105.0
    DEFAULT_PITCH_WIDTH = 68.0
    
    PITCH_KEYPOINTS = {
        "corner_left_top": (0, 0),
        "corner_right_top": (105, 0),
        "corner_left_bottom": (0, 68),
        "corner_right_bottom": (105, 68),
        "penalty_left": (16.5, 34),
        "penalty_right": (88.5, 34),
        "center_circle": (52.5, 34),
    }
    
    def __init__(
        self,
        pitch_length: float = DEFAULT_PITCH_LENGTH,
        pitch_width: float = DEFAULT_PITCH_WIDTH,
        homography_update_threshold: float = 50.0
    ):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        self.update_threshold = homography_update_threshold
        self.homography_matrix: Optional[np.ndarray] = None
        self.prev_keypoints: Optional[Dict] = None
        self._create_pitch_reference()
        
    def _create_pitch_reference(self):
        self.pitch_reference = {}
        for name, (x_pct, y_pct) in self.PITCH_KEYPOINTS.items():
            self.pitch_reference[name] = (x_pct, y_pct)
            
    def update_homography(self, detected_keypoints: Dict[str, Tuple[float, float]]) -> bool:
        if len(detected_keypoints) < 4:
            return False
            
        if self._should_update(detected_keypoints):
            src_points = []
            dst_points = []
            
            for name, camera_pos in detected_keypoints.items():
                if name in self.pitch_reference:
                    src_points.append(list(camera_pos))
                    dst_points.append(list(self.pitch_reference[name]))
            
            if len(src_points) >= 4:
                src = np.array(src_points, dtype=np.float32)
                dst = np.array(dst_points, dtype=np.float32)
                self.homography_matrix, _ = cv2.findHomography(src, dst)
                self.prev_keypoints = detected_keypoints.copy()
                return True
                
        return False
    
    def _should_update(self, keypoints: Dict) -> bool:
        if self.homography_matrix is None or self.prev_keypoints is None:
            return True
            
        common = set(keypoints.keys()) & set(self.prev_keypoints.keys())
        if len(common) < 4:
            return True
            
        mse = 0
        for name in common:
            curr = np.array(keypoints[name])
            prev = np.array(self.prev_keypoints[name])
            mse += np.sum((curr - prev) ** 2)
        mse /= len(common)
        
        return mse > self.update_threshold
    
    def project(self, camera_position: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        if self.homography_matrix is None:
            return None
            
        point = np.array([camera_position[0], camera_position[1], 1.0])
        projected = self.homography_matrix @ point
        projected = projected / projected[2]
        
        return (float(projected[0]), float(projected[1]))
    
    def project_batch(self, positions: List[Tuple[float, float]]) -> List[Optional[Tuple[float, float]]]:
        return [self.project(pos) for pos in positions]
    
    def add_projections_to_tracks(self, tracks: Dict[str, List[Dict]]):
        for obj_type, obj_tracks in tracks.items():
            for frame_track in obj_tracks:
                for track_id, track_info in frame_track.items():
                    if "foot_position" in track_info:
                        pos = track_info["foot_position"]
                    elif "position" in track_info:
                        pos = track_info["position"]
                    elif "center" in track_info:
                        pos = track_info["center"]
                    else:
                        continue
                        
                    pitch_pos = self.project(pos)
                    track_info["pitch_position"] = pitch_pos
                    
    def is_on_pitch(self, pitch_position: Tuple[float, float]) -> bool:
        x, y = pitch_position
        return 0 <= x <= self.pitch_length and 0 <= y <= self.pitch_width
    
    def get_pitch_zone(self, pitch_position: Tuple[float, float], zones: Tuple[int, int] = (3, 3)) -> Tuple[int, int]:
        x, y = pitch_position
        col = min(int(x / self.pitch_length * zones[1]), zones[1] - 1)
        row = min(int(y / self.pitch_width * zones[0]), zones[0] - 1)
        return (row, col)
