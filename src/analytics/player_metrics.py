from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np


@dataclass
class PlayerStats:
    player_id: int
    team: int
    total_distance_m: float = 0.0
    max_speed_kmh: float = 0.0
    avg_speed_kmh: float = 0.0
    sprint_count: int = 0
    sprint_distance_m: float = 0.0
    speeds_per_frame: List[float] = field(default_factory=list)


class PlayerMetrics:
    SPRINT_THRESHOLD = 25.0
    HIGH_SPEED_THRESHOLD = 19.0
    
    def __init__(
        self,
        frame_rate: int = 24,
        speed_window_frames: int = 5,
        distance_unit: str = "meters",
        speed_unit: str = "km/h"
    ):
        self.frame_rate = frame_rate
        self.window = speed_window_frames
        self.distance_unit = distance_unit
        self.speed_unit = speed_unit
        
    def add_to_tracks(self, tracks: Dict[str, List[Dict]]):
        total_distance = {}
        num_frames = len(tracks["players"])
        
        for frame_num in range(0, num_frames, self.window):
            last_frame = min(frame_num + self.window, num_frames - 1)
            
            for player_id in tracks["players"][frame_num]:
                if player_id not in tracks["players"][last_frame]:
                    continue
                
                start_info = tracks["players"][frame_num][player_id]
                end_info = tracks["players"][last_frame][player_id]
                
                start_pos = start_info.get("pitch_position")
                end_pos = end_info.get("pitch_position")
                
                if start_pos is None or end_pos is None:
                    continue
                
                distance = self._calculate_distance(start_pos, end_pos)
                time_elapsed = (last_frame - frame_num) / self.frame_rate
                
                if time_elapsed > 0:
                    speed_mps = distance / time_elapsed
                    speed_kmh = speed_mps * 3.6
                else:
                    speed_kmh = 0.0
                
                if player_id not in total_distance:
                    total_distance[player_id] = 0.0
                total_distance[player_id] += distance
                
                for f in range(frame_num, last_frame + 1):
                    if player_id in tracks["players"][f]:
                        tracks["players"][f][player_id]["speed"] = speed_kmh
                        tracks["players"][f][player_id]["distance"] = total_distance[player_id]
    
    def get_player_stats(self, tracks: Dict[str, List[Dict]]) -> Dict[int, PlayerStats]:
        stats = {}
        speeds = {}
        
        for frame_track in tracks["players"]:
            for player_id, info in frame_track.items():
                if player_id not in stats:
                    stats[player_id] = PlayerStats(
                        player_id=player_id,
                        team=info.get("team", 0)
                    )
                    speeds[player_id] = []
                
                dist = info.get("distance", 0)
                if dist > stats[player_id].total_distance_m:
                    stats[player_id].total_distance_m = dist
                
                speed = info.get("speed")
                if speed is not None:
                    speeds[player_id].append(speed)
                    if speed > stats[player_id].max_speed_kmh:
                        stats[player_id].max_speed_kmh = speed
        
        for player_id, player_speeds in speeds.items():
            if player_speeds:
                stats[player_id].avg_speed_kmh = np.mean(player_speeds)
                stats[player_id].speeds_per_frame = player_speeds
                
                in_sprint = False
                for speed in player_speeds:
                    if speed >= self.SPRINT_THRESHOLD:
                        if not in_sprint:
                            stats[player_id].sprint_count += 1
                            in_sprint = True
                    else:
                        in_sprint = False
        
        return stats
    
    def get_team_stats(self, player_stats: Dict[int, PlayerStats]) -> Dict[int, Dict]:
        team_stats = {}
        
        for stats in player_stats.values():
            team = stats.team
            if team not in team_stats:
                team_stats[team] = {
                    "total_distance": 0,
                    "avg_distance": 0,
                    "avg_max_speed": 0,
                    "total_sprints": 0,
                    "player_count": 0
                }
            
            team_stats[team]["total_distance"] += stats.total_distance_m
            team_stats[team]["avg_max_speed"] += stats.max_speed_kmh
            team_stats[team]["total_sprints"] += stats.sprint_count
            team_stats[team]["player_count"] += 1
        
        for team in team_stats:
            count = team_stats[team]["player_count"]
            if count > 0:
                team_stats[team]["avg_distance"] = team_stats[team]["total_distance"] / count
                team_stats[team]["avg_max_speed"] /= count
        
        return team_stats
    
    def _calculate_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        return np.sqrt((pos2[0] - pos1[0]) ** 2 + (pos2[1] - pos1[1]) ** 2)
