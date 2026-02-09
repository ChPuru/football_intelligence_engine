from typing import Dict, List, Tuple
from dataclasses import dataclass
import numpy as np


@dataclass
class DominanceScore:
    territorial: float
    possession: float
    pressing: float
    overall: float


class DominanceAnalyzer:
    def __init__(
        self,
        territorial_weight: float = 0.4,
        possession_weight: float = 0.4,
        pressing_weight: float = 0.2,
        pitch_length: float = 105.0,
        pitch_width: float = 68.0
    ):
        self.weights = {
            "territorial": territorial_weight,
            "possession": possession_weight,
            "pressing": pressing_weight
        }
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        
    def analyze(
        self,
        tracks: Dict[str, List[Dict]],
        possession_per_frame: List[int],
        window_frames: int = 300
    ) -> Dict[int, List[DominanceScore]]:
        dominance = {1: [], 2: []}
        num_frames = len(tracks["players"])
        
        for start in range(0, num_frames, window_frames):
            end = min(start + window_frames, num_frames)
            
            for team in [1, 2]:
                score = self._calculate_dominance(tracks, possession_per_frame, team, start, end)
                dominance[team].append(score)
                
        return dominance
    
    def _calculate_dominance(
        self,
        tracks: Dict[str, List[Dict]],
        possession: List[int],
        team: int,
        start_frame: int,
        end_frame: int
    ) -> DominanceScore:
        territorial = self._calculate_territorial(tracks, team, start_frame, end_frame)
        poss_slice = possession[start_frame:end_frame]
        possession_pct = sum(1 for p in poss_slice if p == team) / len(poss_slice) * 100
        pressing = self._calculate_pressing(tracks, possession, team, start_frame, end_frame)
        
        overall = (
            self.weights["territorial"] * territorial +
            self.weights["possession"] * possession_pct +
            self.weights["pressing"] * pressing
        )
        
        return DominanceScore(territorial=territorial, possession=possession_pct, pressing=pressing, overall=overall)
    
    def _calculate_territorial(self, tracks: Dict[str, List[Dict]], team: int, start: int, end: int) -> float:
        positions_x = []
        
        for frame_num in range(start, end):
            if frame_num >= len(tracks["players"]):
                break
                
            for player_id, info in tracks["players"][frame_num].items():
                if info.get("team") != team:
                    continue
                    
                pos = info.get("pitch_position")
                if pos is not None:
                    positions_x.append(pos[0])
        
        if not positions_x:
            return 50.0
        
        avg_x = np.mean(positions_x)
        
        if team == 1:
            territorial = (avg_x / self.pitch_length) * 100
        else:
            territorial = ((self.pitch_length - avg_x) / self.pitch_length) * 100
            
        return min(100, max(0, territorial))
    
    def _calculate_pressing(
        self,
        tracks: Dict[str, List[Dict]],
        possession: List[int],
        team: int,
        start: int,
        end: int
    ) -> float:
        press_distances = []
        
        for frame_num in range(start, end):
            if frame_num >= len(tracks["players"]) or frame_num >= len(tracks["ball"]):
                break
            
            if possession[frame_num] == team:
                continue
                
            if 1 not in tracks["ball"][frame_num]:
                continue
                
            ball_pos = tracks["ball"][frame_num][1].get("pitch_position")
            if ball_pos is None:
                continue
            
            min_dist = float('inf')
            for player_id, info in tracks["players"][frame_num].items():
                if info.get("team") != team:
                    continue
                    
                player_pos = info.get("pitch_position")
                if player_pos is None:
                    continue
                    
                dist = np.sqrt((player_pos[0] - ball_pos[0]) ** 2 + (player_pos[1] - ball_pos[1]) ** 2)
                min_dist = min(min_dist, dist)
            
            if min_dist < float('inf'):
                press_distances.append(min_dist)
        
        if not press_distances:
            return 50.0
        
        avg_press_dist = np.mean(press_distances)
        pressing_score = max(0, 100 - (avg_press_dist / 20 * 100))
        
        return min(100, pressing_score)
    
    def get_dominant_team(self, dominance: Dict[int, List[DominanceScore]], window_idx: int) -> Tuple[int, float]:
        score_1 = dominance[1][window_idx].overall if window_idx < len(dominance[1]) else 50
        score_2 = dominance[2][window_idx].overall if window_idx < len(dominance[2]) else 50
        
        if score_1 > score_2:
            return (1, score_1 - score_2)
        else:
            return (2, score_2 - score_1)
