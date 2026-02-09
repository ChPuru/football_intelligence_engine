from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull


@dataclass
class TeamShape:
    centroid: Tuple[float, float]
    spread_x: float
    spread_y: float
    convex_hull_area: float
    avg_player_distance: float


class SpatialAnalysis:
    PITCH_LENGTH = 105.0
    PITCH_WIDTH = 68.0
    
    def __init__(
        self,
        zone_divisions: Tuple[int, int] = (3, 3),
        pitch_length: float = PITCH_LENGTH,
        pitch_width: float = PITCH_WIDTH
    ):
        self.zones = zone_divisions
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        
    def get_team_shape(self, positions: List[Tuple[float, float]]) -> Optional[TeamShape]:
        if len(positions) < 3:
            return None
            
        positions = np.array(positions)
        centroid = np.mean(positions, axis=0)
        spread_x = np.std(positions[:, 0])
        spread_y = np.std(positions[:, 1])
        
        try:
            hull = ConvexHull(positions)
            hull_area = hull.volume
        except Exception:
            hull_area = 0.0
        
        distances = []
        for i, p1 in enumerate(positions):
            for p2 in positions[i+1:]:
                dist = np.sqrt(np.sum((p1 - p2) ** 2))
                distances.append(dist)
        avg_distance = np.mean(distances) if distances else 0.0
        
        return TeamShape(
            centroid=tuple(centroid),
            spread_x=float(spread_x),
            spread_y=float(spread_y),
            convex_hull_area=float(hull_area),
            avg_player_distance=float(avg_distance)
        )
    
    def get_zone_occupation(self, player_tracks: Dict[int, Dict], team: Optional[int] = None) -> np.ndarray:
        zones = np.zeros(self.zones, dtype=int)
        zone_width = self.pitch_length / self.zones[1]
        zone_height = self.pitch_width / self.zones[0]
        
        for player_id, info in player_tracks.items():
            if team is not None and info.get("team") != team:
                continue
                
            pos = info.get("pitch_position")
            if pos is None:
                continue
            
            col = min(int(pos[0] / zone_width), self.zones[1] - 1)
            row = min(int(pos[1] / zone_height), self.zones[0] - 1)
            col = max(0, col)
            row = max(0, row)
            zones[row, col] += 1
            
        return zones
    
    def get_team_positions(self, player_tracks: Dict[int, Dict], team: int) -> List[Tuple[float, float]]:
        positions = []
        for info in player_tracks.values():
            if info.get("team") == team:
                pos = info.get("pitch_position")
                if pos is not None:
                    positions.append(pos)
        return positions
    
    def calculate_compactness(self, positions: List[Tuple[float, float]]) -> float:
        if len(positions) < 2:
            return 0.0
            
        positions = np.array(positions)
        centroid = np.mean(positions, axis=0)
        distances = np.sqrt(np.sum((positions - centroid) ** 2, axis=1))
        return float(np.mean(distances))
    
    def calculate_width_depth(self, positions: List[Tuple[float, float]]) -> Tuple[float, float]:
        if len(positions) < 2:
            return (0.0, 0.0)
            
        positions = np.array(positions)
        width = np.max(positions[:, 1]) - np.min(positions[:, 1])
        depth = np.max(positions[:, 0]) - np.min(positions[:, 0])
        
        return (float(width), float(depth))
    
    def get_line_breaking_passes_zones(self, attacking_direction: str = "right") -> List[Tuple[int, int]]:
        if attacking_direction == "right":
            return [(r, self.zones[1] - 1) for r in range(self.zones[0])]
        else:
            return [(r, 0) for r in range(self.zones[0])]
