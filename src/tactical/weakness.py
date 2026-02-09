from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class Weakness:
    weakness_type: str
    frame: int
    team: int
    location: Tuple[float, float]
    severity: float
    description: str


class WeaknessDetector:
    GAP_THRESHOLD = 15.0
    RECOVERY_THRESHOLD = 2.0
    FLANK_EXPOSURE = 10.0
    
    def __init__(
        self,
        defensive_gap_threshold: float = GAP_THRESHOLD,
        pressure_delay_threshold: float = RECOVERY_THRESHOLD,
        pitch_length: float = 105.0,
        pitch_width: float = 68.0,
        frame_rate: int = 24
    ):
        self.gap_threshold = defensive_gap_threshold
        self.recovery_threshold = pressure_delay_threshold
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        self.frame_rate = frame_rate
        
    def analyze(self, tracks: Dict[str, List[Dict]], possession_per_frame: List[int]) -> List[Weakness]:
        weaknesses = []
        num_frames = len(tracks["players"])
        
        for frame_num in range(num_frames):
            possessing_team = possession_per_frame[frame_num] if frame_num < len(possession_per_frame) else 1
            defending_team = 3 - possessing_team
            
            defending_positions = self._get_team_positions(tracks["players"][frame_num], defending_team)
            attacking_positions = self._get_team_positions(tracks["players"][frame_num], possessing_team)
            
            ball_pos = None
            if 1 in tracks["ball"][frame_num]:
                ball_pos = tracks["ball"][frame_num][1].get("pitch_position")
            
            gaps = self._find_defensive_gaps(defending_positions, defending_team, frame_num)
            weaknesses.extend(gaps)
            
            if ball_pos:
                pressure_weakness = self._check_pressure(defending_positions, ball_pos, defending_team, frame_num)
                if pressure_weakness:
                    weaknesses.append(pressure_weakness)
            
            outnumbered = self._check_outnumbered(defending_positions, attacking_positions, defending_team, frame_num)
            if outnumbered:
                weaknesses.append(outnumbered)
        
        return weaknesses
    
    def _get_team_positions(self, player_frame: Dict[int, Dict], team: int) -> List[Tuple[float, float]]:
        positions = []
        for info in player_frame.values():
            if info.get("team") == team:
                pos = info.get("pitch_position")
                if pos is not None:
                    positions.append(pos)
        return positions
    
    def _find_defensive_gaps(self, positions: List[Tuple[float, float]], team: int, frame: int) -> List[Weakness]:
        weaknesses = []
        
        if len(positions) < 2:
            return weaknesses
        
        sorted_positions = sorted(positions, key=lambda p: p[1])
        
        for i in range(len(sorted_positions) - 1):
            gap = sorted_positions[i+1][1] - sorted_positions[i][1]
            
            if gap > self.gap_threshold:
                gap_x = (sorted_positions[i][0] + sorted_positions[i+1][0]) / 2
                gap_y = (sorted_positions[i][1] + sorted_positions[i+1][1]) / 2
                severity = min(100, (gap / self.gap_threshold) * 50)
                
                weaknesses.append(Weakness(
                    weakness_type="defensive_gap",
                    frame=frame,
                    team=team,
                    location=(gap_x, gap_y),
                    severity=severity,
                    description=f"Gap of {gap:.1f}m between defenders"
                ))
                
        return weaknesses
    
    def _check_pressure(
        self,
        defending_positions: List[Tuple[float, float]],
        ball_pos: Tuple[float, float],
        team: int,
        frame: int
    ) -> Optional[Weakness]:
        if not defending_positions:
            return None
            
        min_dist = float('inf')
        for pos in defending_positions:
            dist = np.sqrt((pos[0] - ball_pos[0])**2 + (pos[1] - ball_pos[1])**2)
            min_dist = min(min_dist, dist)
        
        if min_dist > 5.0:
            severity = min(100, (min_dist - 5) / 10 * 100)
            
            return Weakness(
                weakness_type="slow_pressure",
                frame=frame,
                team=team,
                location=ball_pos,
                severity=severity,
                description=f"Nearest defender {min_dist:.1f}m from ball"
            )
            
        return None
    
    def _check_outnumbered(
        self,
        defending_positions: List[Tuple[float, float]],
        attacking_positions: List[Tuple[float, float]],
        defending_team: int,
        frame: int
    ) -> Optional[Weakness]:
        if not defending_positions or not attacking_positions:
            return None
        
        if defending_team == 1:
            danger_zone_x = (0, 35)
        else:
            danger_zone_x = (70, 105)
        
        defenders_in_zone = sum(1 for pos in defending_positions if danger_zone_x[0] <= pos[0] <= danger_zone_x[1])
        attackers_in_zone = sum(1 for pos in attacking_positions if danger_zone_x[0] <= pos[0] <= danger_zone_x[1])
        
        if attackers_in_zone > defenders_in_zone + 1:
            severity = min(100, (attackers_in_zone - defenders_in_zone) * 25)
            
            return Weakness(
                weakness_type="outnumbered",
                frame=frame,
                team=defending_team,
                location=((danger_zone_x[0] + danger_zone_x[1]) / 2, self.pitch_width / 2),
                severity=severity,
                description=f"{attackers_in_zone}v{defenders_in_zone} in defensive third"
            )
            
        return None
    
    def summarize(self, weaknesses: List[Weakness]) -> Dict:
        summary = {"total_weaknesses": len(weaknesses), "by_type": {}, "by_team": {1: 0, 2: 0}, "avg_severity": 0}
        
        if not weaknesses:
            return summary
        
        for w in weaknesses:
            if w.weakness_type not in summary["by_type"]:
                summary["by_type"][w.weakness_type] = 0
            summary["by_type"][w.weakness_type] += 1
            summary["by_team"][w.team] += 1
        
        summary["avg_severity"] = np.mean([w.severity for w in weaknesses])
        
        return summary
