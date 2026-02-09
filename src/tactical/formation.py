from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class FormationMatch:
    formation: str
    confidence: float
    player_assignments: Dict[int, str]


class FormationAnalyzer:
    TEMPLATES = {
        "4-4-2": [
            (0.15, 0.2), (0.15, 0.4), (0.15, 0.6), (0.15, 0.8),
            (0.4, 0.15), (0.4, 0.4), (0.4, 0.6), (0.4, 0.85),
            (0.7, 0.35), (0.7, 0.65)
        ],
        "4-3-3": [
            (0.15, 0.2), (0.15, 0.4), (0.15, 0.6), (0.15, 0.8),
            (0.4, 0.3), (0.4, 0.5), (0.4, 0.7),
            (0.7, 0.2), (0.7, 0.5), (0.7, 0.8)
        ],
        "3-5-2": [
            (0.15, 0.3), (0.15, 0.5), (0.15, 0.7),
            (0.35, 0.1), (0.35, 0.35), (0.35, 0.5), (0.35, 0.65), (0.35, 0.9),
            (0.7, 0.35), (0.7, 0.65)
        ],
        "4-2-3-1": [
            (0.15, 0.2), (0.15, 0.4), (0.15, 0.6), (0.15, 0.8),
            (0.35, 0.4), (0.35, 0.6),
            (0.55, 0.2), (0.55, 0.5), (0.55, 0.8),
            (0.75, 0.5)
        ],
        "5-3-2": [
            (0.12, 0.1), (0.15, 0.3), (0.15, 0.5), (0.15, 0.7), (0.12, 0.9),
            (0.4, 0.3), (0.4, 0.5), (0.4, 0.7),
            (0.7, 0.35), (0.7, 0.65)
        ]
    }
    
    POSITION_LABELS = {
        "4-4-2": ["LB", "LCB", "RCB", "RB", "LM", "LCM", "RCM", "RM", "LS", "RS"],
        "4-3-3": ["LB", "LCB", "RCB", "RB", "LCM", "CDM", "RCM", "LW", "ST", "RW"],
        "3-5-2": ["LCB", "CB", "RCB", "LWB", "LCM", "CDM", "RCM", "RWB", "LS", "RS"],
        "4-2-3-1": ["LB", "LCB", "RCB", "RB", "LCDM", "RCDM", "LAM", "CAM", "RAM", "ST"],
        "5-3-2": ["LWB", "LCB", "CB", "RCB", "RWB", "LCM", "CM", "RCM", "LS", "RS"]
    }
    
    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        
    def detect(self, player_positions: List[Tuple[float, float]], attacking_direction: str = "right") -> Optional[FormationMatch]:
        if len(player_positions) != 10:
            return None
        
        normalized = self._normalize_positions(player_positions, attacking_direction)
        
        best_match = None
        best_score = float('inf')
        
        for formation, template in self.TEMPLATES.items():
            score, assignments = self._match_template(normalized, template)
            
            if score < best_score:
                best_score = score
                best_match = formation
                best_assignments = assignments
        
        if best_match is None:
            return None
        
        confidence = max(0, 100 - best_score * 100)
        
        labels = self.POSITION_LABELS.get(best_match, [])
        player_assignments = {}
        for i, (player_idx, template_idx) in enumerate(best_assignments.items()):
            if template_idx < len(labels):
                player_assignments[player_idx] = labels[template_idx]
        
        return FormationMatch(formation=best_match, confidence=confidence, player_assignments=player_assignments)
    
    def _normalize_positions(self, positions: List[Tuple[float, float]], direction: str) -> np.ndarray:
        normalized = np.array(positions)
        
        if direction == "left":
            normalized[:, 0] = self.pitch_length - normalized[:, 0]
        
        normalized[:, 0] /= self.pitch_length
        normalized[:, 1] /= self.pitch_width
        
        return normalized
    
    def _match_template(self, positions: np.ndarray, template: List[Tuple[float, float]]) -> Tuple[float, Dict[int, int]]:
        template = np.array(template)
        n = len(positions)
        m = len(template)
        
        dist_matrix = np.zeros((n, m))
        for i, pos in enumerate(positions):
            for j, temp in enumerate(template):
                dist_matrix[i, j] = np.sqrt(np.sum((pos - temp) ** 2))
        
        assignments = {}
        used_template = set()
        
        for _ in range(min(n, m)):
            min_dist = float('inf')
            min_i, min_j = 0, 0
            
            for i in range(n):
                if i in assignments:
                    continue
                for j in range(m):
                    if j in used_template:
                        continue
                    if dist_matrix[i, j] < min_dist:
                        min_dist = dist_matrix[i, j]
                        min_i, min_j = i, j
            
            assignments[min_i] = min_j
            used_template.add(min_j)
        
        error = sum(dist_matrix[i, j] for i, j in assignments.items())
        avg_error = error / len(assignments) if assignments else float('inf')
        
        return avg_error, assignments
    
    def analyze_over_time(self, tracks: Dict[str, List[Dict]], team: int, sample_interval: int = 100) -> Dict[str, int]:
        formation_counts = {}
        
        for frame_num in range(0, len(tracks["players"]), sample_interval):
            positions = []
            for info in tracks["players"][frame_num].values():
                if info.get("team") == team:
                    pos = info.get("pitch_position")
                    if pos is not None:
                        positions.append(pos)
            
            if len(positions) == 10:
                match = self.detect(positions)
                if match:
                    if match.formation not in formation_counts:
                        formation_counts[match.formation] = 0
                    formation_counts[match.formation] += 1
        
        return formation_counts
