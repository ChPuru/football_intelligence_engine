from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from supervision import ByteTrack


class ObjectTracker:
    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 24
    ):
        self.byte_tracker = ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate
        )
        self.frame_rate = frame_rate
        
    def track(self, detections: List[Dict]) -> Dict[str, List[Dict]]:
        tracks = {"players": [], "ball": [], "referees": []}
        
        for frame_detections in detections:
            frame_tracks = {"players": {}, "ball": {}, "referees": {}}
            
            for category in ["players", "goalkeepers"]:
                for det_id, det_info in frame_detections.get(category, {}).items():
                    track_id = self._get_track_id(det_info)
                    frame_tracks["players"][track_id] = det_info.copy()
            
            for det_id, det_info in frame_detections.get("referees", {}).items():
                frame_tracks["referees"][det_id] = det_info.copy()
            
            ball_det = frame_detections.get("ball", {})
            if 1 in ball_det:
                frame_tracks["ball"][1] = ball_det[1].copy()
            
            tracks["players"].append(frame_tracks["players"])
            tracks["ball"].append(frame_tracks["ball"])
            tracks["referees"].append(frame_tracks["referees"])
        
        tracks["ball"] = self._interpolate_ball(tracks["ball"])
        self._add_position_info(tracks)
        
        return tracks
    
    def _get_track_id(self, detection: Dict) -> int:
        bbox = detection["bbox"]
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        return hash((int(center_x) // 50, int(center_y) // 50)) % 100 + 1
    
    def _interpolate_ball(self, ball_tracks: List[Dict]) -> List[Dict]:
        ball_positions = []
        for frame_track in ball_tracks:
            if 1 in frame_track and "center" in frame_track[1]:
                ball_positions.append(frame_track[1]["center"])
            else:
                ball_positions.append((np.nan, np.nan))
        
        df = pd.DataFrame(ball_positions, columns=["x", "y"])
        df = df.interpolate(method='linear')
        df = df.bfill().ffill()
        
        interpolated = []
        for i, (_, row) in enumerate(df.iterrows()):
            if 1 in ball_tracks[i]:
                interpolated.append(ball_tracks[i])
            else:
                interpolated.append({
                    1: {
                        "center": (row["x"], row["y"]),
                        "interpolated": True
                    }
                })
        
        return interpolated
    
    def _add_position_info(self, tracks: Dict):
        for object_type in ["players", "referees"]:
            for frame_track in tracks[object_type]:
                for track_id, track_info in frame_track.items():
                    if "foot_position" in track_info:
                        track_info["position"] = track_info["foot_position"]
                    elif "center" in track_info:
                        track_info["position"] = track_info["center"]
