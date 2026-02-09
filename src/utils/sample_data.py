from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


class SampleDataGenerator:
    FORMATIONS = {
        "4-4-2": [(10, 34), (20, 10), (20, 28), (20, 40), (20, 58), (45, 10), (45, 28), (45, 40), (45, 58), (70, 28), (70, 40)],
        "4-3-3": [(10, 34), (20, 10), (20, 28), (20, 40), (20, 58), (45, 20), (45, 34), (45, 48), (75, 15), (75, 34), (75, 53)]
    }
    
    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0, frame_rate: int = 24):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        self.frame_rate = frame_rate
        
    def generate_tracking_data(self, n_frames: int = 1000, formation_1: str = "4-4-2", formation_2: str = "4-3-3") -> Dict[str, List[Dict]]:
        tracks = {"players": [], "ball": [], "referees": []}
        team_1_base = self.FORMATIONS.get(formation_1, self.FORMATIONS["4-4-2"])
        team_2_base = [(self.pitch_length - x, y) for x, y in self.FORMATIONS.get(formation_2, self.FORMATIONS["4-3-3"])]
        ball_x, ball_y = self.pitch_length / 2, self.pitch_width / 2
        
        for frame in range(n_frames):
            players = {}
            t = frame / self.frame_rate
            team_1_shift = np.sin(t * 0.5) * 10
            team_2_shift = np.cos(t * 0.5) * 10
            
            for i, (bx, by) in enumerate(team_1_base):
                player_id = i + 1
                noise_x = np.random.randn() * 1.5
                noise_y = np.random.randn() * 1.5
                x = np.clip(bx + team_1_shift + noise_x, 2, self.pitch_length - 2)
                y = np.clip(by + noise_y, 2, self.pitch_width - 2)
                players[player_id] = {"team": 1, "pitch_position": (x, y), "bbox": (100 + i*10, 100, 150 + i*10, 200), "speed": abs(np.random.randn() * 5 + 8)}
                
            for i, (bx, by) in enumerate(team_2_base):
                player_id = i + 12
                noise_x = np.random.randn() * 1.5
                noise_y = np.random.randn() * 1.5
                x = np.clip(bx + team_2_shift + noise_x, 2, self.pitch_length - 2)
                y = np.clip(by + noise_y, 2, self.pitch_width - 2)
                players[player_id] = {"team": 2, "pitch_position": (x, y), "bbox": (500 + i*10, 100, 550 + i*10, 200), "speed": abs(np.random.randn() * 5 + 8)}
            
            tracks["players"].append(players)
            ball_x += np.random.randn() * 2
            ball_y += np.random.randn() * 1.5
            ball_x = np.clip(ball_x, 0, self.pitch_length)
            ball_y = np.clip(ball_y, 0, self.pitch_width)
            tracks["ball"].append({1: {"pitch_position": (ball_x, ball_y), "center": (ball_x, ball_y)}})
            tracks["referees"].append({1: {"pitch_position": (52.5, 34), "team": 0}})
            
        return tracks
    
    def generate_match_history(self, teams: List[str], n_matches: int = 100) -> pd.DataFrame:
        data = []
        for _ in range(n_matches):
            home, away = np.random.choice(teams, 2, replace=False)
            home_goals = np.random.poisson(1.5)
            away_goals = np.random.poisson(1.2)
            data.append({"home_team": home, "away_team": away, "home_goals": home_goals, "away_goals": away_goals})
        return pd.DataFrame(data)
    
    def generate_possession_data(self, n_frames: int = 1000) -> Dict:
        possession_per_frame = []
        current_team = 1
        for _ in range(n_frames):
            if np.random.random() < 0.03:
                current_team = 3 - current_team
            possession_per_frame.append(current_team)
        team_1_count = sum(1 for p in possession_per_frame if p == 1)
        changes = sum(1 for i in range(1, len(possession_per_frame)) if possession_per_frame[i] != possession_per_frame[i-1])
        return {"possession_per_frame": possession_per_frame, "overall_possession": {1: team_1_count / n_frames * 100, 2: (n_frames - team_1_count) / n_frames * 100}, "possession_changes": changes}
    
    def generate_player_stats(self, n_players: int = 22) -> Dict:
        from dataclasses import dataclass, field
        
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
        
        stats = {}
        for i in range(n_players):
            player_id = i + 1
            team = 1 if i < 11 else 2
            stats[player_id] = PlayerStats(
                player_id=player_id,
                team=team,
                total_distance_m=np.random.uniform(8000, 12000),
                max_speed_kmh=np.random.uniform(28, 35),
                avg_speed_kmh=np.random.uniform(7, 10),
                sprint_count=np.random.randint(20, 50),
                sprint_distance_m=np.random.uniform(500, 1500)
            )
        return stats
    
    def save_sample_data(self, output_dir: str):
        import os
        import json
        os.makedirs(output_dir, exist_ok=True)
        tracks = self.generate_tracking_data(500)
        simplified_tracks = {"players": [{k: {"team": v["team"], "pitch_position": v["pitch_position"]} for k, v in frame.items()} for frame in tracks["players"]], "ball": [frame for frame in tracks["ball"]]}
        with open(os.path.join(output_dir, "sample_tracks.json"), "w") as f:
            json.dump(simplified_tracks, f)
        teams = ["Manchester City", "Liverpool", "Arsenal", "Chelsea", "Manchester United", "Tottenham", "Newcastle", "Brighton"]
        matches = self.generate_match_history(teams, 200)
        matches.to_csv(os.path.join(output_dir, "sample_matches.csv"), index=False)
        possession = self.generate_possession_data(500)
        with open(os.path.join(output_dir, "sample_possession.json"), "w") as f:
            json.dump({"possession_per_frame": possession["possession_per_frame"], "overall_possession": possession["overall_possession"], "possession_changes": possession["possession_changes"]}, f)
