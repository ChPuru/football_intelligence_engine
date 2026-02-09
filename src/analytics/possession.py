from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class PossessionSpell:
    team: int
    start_frame: int
    end_frame: int
    duration_seconds: float
    
    
class PossessionAnalyzer:
    def __init__(
        self,
        ball_proximity_threshold: float = 2.0,
        min_possession_duration: float = 0.5,
        frame_rate: int = 24
    ):
        self.proximity_threshold = ball_proximity_threshold
        self.min_duration = min_possession_duration
        self.frame_rate = frame_rate
        
    def analyze(self, tracks: Dict[str, List[Dict]]) -> Dict:
        possession_per_frame = []
        num_frames = len(tracks["players"])
        
        for frame_num in range(num_frames):
            possessing_team = self._get_possessing_team(
                tracks["players"][frame_num],
                tracks["ball"][frame_num] if frame_num < len(tracks["ball"]) else {}
            )
            possession_per_frame.append(possessing_team)
        
        possession_per_frame = self._fill_possession_gaps(possession_per_frame)
        stats = self._calculate_stats(possession_per_frame)
        
        return {
            "possession_per_frame": possession_per_frame,
            "overall_possession": stats["overall"],
            "possession_spells": stats["spells"],
            "possession_changes": stats["changes"]
        }
    
    def _get_possessing_team(self, players: Dict[int, Dict], ball: Dict) -> Optional[int]:
        if not ball or 1 not in ball:
            return None
            
        ball_pos = ball[1].get("pitch_position")
        if ball_pos is None:
            return None
        
        min_distance = float('inf')
        possessing_team = None
        
        for player_id, player_info in players.items():
            player_pos = player_info.get("pitch_position")
            if player_pos is None:
                continue
                
            distance = np.sqrt(
                (player_pos[0] - ball_pos[0]) ** 2 +
                (player_pos[1] - ball_pos[1]) ** 2
            )
            
            if distance < min_distance and distance < self.proximity_threshold:
                min_distance = distance
                possessing_team = player_info.get("team")
                
        return possessing_team
    
    def _fill_possession_gaps(self, possession: List[Optional[int]]) -> List[int]:
        filled = []
        last_known = 1
        
        for p in possession:
            if p is not None:
                last_known = p
            filled.append(last_known)
            
        return filled
    
    def _calculate_stats(self, possession: List[int]) -> Dict:
        total_frames = len(possession)
        team_1_frames = sum(1 for p in possession if p == 1)
        team_2_frames = total_frames - team_1_frames
        
        overall = {
            1: team_1_frames / total_frames * 100 if total_frames > 0 else 50,
            2: team_2_frames / total_frames * 100 if total_frames > 0 else 50
        }
        
        spells = []
        current_team = possession[0] if possession else 1
        spell_start = 0
        
        for i, team in enumerate(possession):
            if team != current_team:
                duration = (i - spell_start) / self.frame_rate
                if duration >= self.min_duration:
                    spells.append(PossessionSpell(
                        team=current_team,
                        start_frame=spell_start,
                        end_frame=i - 1,
                        duration_seconds=duration
                    ))
                current_team = team
                spell_start = i
        
        duration = (len(possession) - spell_start) / self.frame_rate
        if duration >= self.min_duration:
            spells.append(PossessionSpell(
                team=current_team,
                start_frame=spell_start,
                end_frame=len(possession) - 1,
                duration_seconds=duration
            ))
        
        changes = sum(1 for i in range(1, len(possession)) if possession[i] != possession[i-1])
        
        return {"overall": overall, "spells": spells, "changes": changes}
    
    def get_possession_at_time(self, possession_per_frame: List[int], time_seconds: float) -> Dict[int, float]:
        frame = int(time_seconds * self.frame_rate)
        frame = min(frame, len(possession_per_frame))
        
        if frame == 0:
            return {1: 50.0, 2: 50.0}
            
        subset = possession_per_frame[:frame]
        team_1 = sum(1 for p in subset if p == 1)
        
        return {
            1: team_1 / frame * 100,
            2: (frame - team_1) / frame * 100
        }
