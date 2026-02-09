from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from sklearn.cluster import KMeans


class TeamClassifier:
    def __init__(self, n_clusters: int = 2, use_lab_color: bool = True):
        self.n_clusters = n_clusters
        self.use_lab = use_lab_color
        self.kmeans: Optional[KMeans] = None
        self.team_colors: Dict[int, np.ndarray] = {}
        
    def fit(self, frame: np.ndarray, player_detections: Dict[int, Dict]):
        player_colors = []
        
        for player_id, det_info in player_detections.items():
            bbox = det_info.get("bbox")
            if bbox is None:
                continue
            
            color = self._extract_jersey_color(frame, bbox)
            if color is not None:
                player_colors.append(color)
        
        if len(player_colors) < self.n_clusters:
            return False
        
        player_colors = np.array(player_colors)
        
        self.kmeans = KMeans(n_clusters=self.n_clusters, init="k-means++", n_init=10, random_state=42)
        self.kmeans.fit(player_colors)
        
        for i in range(self.n_clusters):
            self.team_colors[i + 1] = self.kmeans.cluster_centers_[i]
        
        return True
    
    def predict(self, frame: np.ndarray, bbox: Tuple) -> int:
        if self.kmeans is None:
            return 1
        
        color = self._extract_jersey_color(frame, bbox)
        if color is None:
            return 1
        
        team_idx = self.kmeans.predict([color])[0]
        return team_idx + 1
    
    def classify_all(self, frame: np.ndarray, player_detections: Dict[int, Dict]) -> Dict[int, int]:
        assignments = {}
        
        for player_id, det_info in player_detections.items():
            bbox = det_info.get("bbox")
            if bbox is None:
                assignments[player_id] = 1
                continue
            
            team = self.predict(frame, bbox)
            assignments[player_id] = team
        
        return assignments
    
    def add_team_to_tracks(self, frame: np.ndarray, tracks: Dict[str, List[Dict]]):
        if not tracks["players"]:
            return
        
        first_frame_players = tracks["players"][0]
        if not self.kmeans and first_frame_players:
            self.fit(frame, first_frame_players)
        
        for frame_track in tracks["players"]:
            for player_id, info in frame_track.items():
                if "team" not in info and "bbox" in info:
                    info["team"] = self.predict(frame, info["bbox"])
    
    def _extract_jersey_color(self, frame: np.ndarray, bbox: Tuple) -> Optional[np.ndarray]:
        x1, y1, x2, y2 = map(int, bbox)
        
        height = y2 - y1
        jersey_y1 = y1 + int(height * 0.15)
        jersey_y2 = y1 + int(height * 0.45)
        
        x1 = max(0, x1)
        y1 = max(0, jersey_y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], jersey_y2)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        player_crop = frame[y1:y2, x1:x2]
        
        if player_crop.size == 0:
            return None
        
        if self.use_lab:
            player_crop = cv2.cvtColor(player_crop, cv2.COLOR_BGR2LAB)
        
        pixels = player_crop.reshape(-1, 3)
        
        kmeans = KMeans(n_clusters=2, n_init=1, random_state=42)
        kmeans.fit(pixels)
        
        labels = kmeans.labels_
        cluster_counts = np.bincount(labels)
        
        corners = [pixels[0], pixels[player_crop.shape[1]-1]]
        corner_clusters = kmeans.predict(corners)
        bg_cluster = np.bincount(corner_clusters).argmax()
        
        jersey_cluster = 1 - bg_cluster
        
        return kmeans.cluster_centers_[jersey_cluster]
    
    def get_team_color_bgr(self, team: int) -> Tuple[int, int, int]:
        if team not in self.team_colors:
            return (0, 255, 0) if team == 1 else (0, 0, 255)
        
        color = self.team_colors[team]
        
        if self.use_lab:
            lab = np.uint8([[color]])
            bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            return tuple(map(int, bgr[0, 0]))
        
        return tuple(map(int, color))
