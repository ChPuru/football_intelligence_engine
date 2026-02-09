from typing import Dict, List, Tuple, Optional
import numpy as np
import cv2


class AdvancedVisualizer:
    TEAM_COLORS = {1: (66, 66, 255), 2: (255, 66, 66)}
    
    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0, scale: float = 10.0, margin: int = 50):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        self.scale = scale
        self.margin = margin
        self.width = int(pitch_length * scale) + 2 * margin
        self.height = int(pitch_width * scale) + 2 * margin
        
    def create_heatmap(self, positions: List[Tuple[float, float]], resolution: int = 50, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        grid_w = int(resolution * self.pitch_length / self.pitch_width)
        heatmap = np.zeros((resolution, grid_w))
        
        for x, y in positions:
            col = int(x / self.pitch_length * (grid_w - 1))
            row = int(y / self.pitch_width * (resolution - 1))
            col = min(max(col, 0), grid_w - 1)
            row = min(max(row, 0), resolution - 1)
            heatmap[row, col] += 1
            
        heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
            
        colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), colormap)
        return cv2.resize(colored, (self.width, self.height))
        
    def create_passing_network(self, passes: List[Dict], positions: Dict[int, Tuple[float, float]]) -> np.ndarray:
        pitch = self._draw_empty_pitch()
        
        pass_counts = {}
        for p in passes:
            key = (p.get("from_player"), p.get("to_player"))
            pass_counts[key] = pass_counts.get(key, 0) + 1
        
        if not pass_counts:
            return pitch
            
        max_count = max(pass_counts.values())
        
        for (from_p, to_p), count in pass_counts.items():
            if from_p in positions and to_p in positions:
                p1 = self._to_pixel(*positions[from_p])
                p2 = self._to_pixel(*positions[to_p])
                thickness = max(1, int(count / max_count * 5))
                cv2.line(pitch, p1, p2, (200, 200, 100), thickness)
        
        for player_id, pos in positions.items():
            px, py = self._to_pixel(*pos)
            cv2.circle(pitch, (px, py), 10, (255, 255, 255), -1)
            cv2.putText(pitch, str(player_id), (px-5, py+5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            
        return pitch
        
    def create_voronoi_zones(self, player_positions: Dict[int, Tuple[float, float]]) -> np.ndarray:
        from scipy.spatial import Voronoi
        
        pitch = self._draw_empty_pitch()
        
        if len(player_positions) < 3:
            return pitch
            
        points = []
        player_ids = []
        teams = {}
        
        for pid, pos in player_positions.items():
            points.append(pos)
            player_ids.append(pid)
            teams[pid] = 1 if pid <= 11 else 2
        
        points = np.array(points)
        
        boundary_points = [(-50, -50), (-50, 120), (150, -50), (150, 120)]
        all_points = np.vstack([points, boundary_points])
        
        try:
            vor = Voronoi(all_points)
            
            for i, region_idx in enumerate(vor.point_region[:len(points)]):
                region = vor.regions[region_idx]
                if -1 in region or len(region) == 0:
                    continue
                    
                vertices = []
                for idx in region:
                    px, py = self._to_pixel(vor.vertices[idx][0], vor.vertices[idx][1])
                    vertices.append([px, py])
                
                if vertices:
                    vertices = np.array(vertices, dtype=np.int32)
                    team = teams.get(player_ids[i], 1)
                    color = (100, 100, 180) if team == 1 else (180, 100, 100)
                    cv2.fillPoly(pitch, [vertices], color)
        except:
            pass
        
        for pid, pos in player_positions.items():
            px, py = self._to_pixel(*pos)
            cv2.circle(pitch, (px, py), 8, self.TEAM_COLORS.get(teams.get(pid, 1), (0, 255, 0)), -1)
            
        return pitch
        
    def create_momentum_chart(self, momentum_values: List[float], size: Tuple[int, int] = (800, 200)) -> np.ndarray:
        chart = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
        
        mid_y = size[1] // 2
        cv2.line(chart, (0, mid_y), (size[0], mid_y), (200, 200, 200), 1)
        
        if not momentum_values:
            return chart
            
        n = len(momentum_values)
        points = []
        
        for i, val in enumerate(momentum_values):
            x = int(i / n * size[0])
            y = int(mid_y - (val / 100 * (size[1] // 2 - 10)))
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        
        for i in range(1, len(points)):
            color = (66, 66, 255) if momentum_values[i] > 0 else (255, 66, 66)
            cv2.line(chart, tuple(points[i-1]), tuple(points[i]), color, 2)
        
        cv2.putText(chart, "Team 1", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (66, 66, 255), 1)
        cv2.putText(chart, "Team 2", (10, size[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 66, 66), 1)
        
        return chart
        
    def create_prediction_bars(self, home_prob: float, draw_prob: float, away_prob: float, size: Tuple[int, int] = (400, 100)) -> np.ndarray:
        chart = np.ones((size[1], size[0], 3), dtype=np.uint8) * 255
        bar_height = 30
        bar_y = (size[1] - bar_height) // 2
        
        total = home_prob + draw_prob + away_prob
        if total > 0:
            home_width = int(home_prob / total * size[0])
            draw_width = int(draw_prob / total * size[0])
            away_width = size[0] - home_width - draw_width
            
            cv2.rectangle(chart, (0, bar_y), (home_width, bar_y + bar_height), (50, 200, 50), -1)
            cv2.rectangle(chart, (home_width, bar_y), (home_width + draw_width, bar_y + bar_height), (200, 200, 50), -1)
            cv2.rectangle(chart, (home_width + draw_width, bar_y), (size[0], bar_y + bar_height), (50, 50, 200), -1)
            
            cv2.putText(chart, f"Home {home_prob*100:.0f}%", (10, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(chart, f"Draw {draw_prob*100:.0f}%", (home_width + 10, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            cv2.putText(chart, f"Away {away_prob*100:.0f}%", (home_width + draw_width + 10, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        return chart
        
    def overlay_on_pitch(self, pitch: np.ndarray, overlay: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        overlay_resized = cv2.resize(overlay, (pitch.shape[1], pitch.shape[0]))
        return cv2.addWeighted(pitch, 1 - alpha, overlay_resized, alpha, 0)
        
    def _draw_empty_pitch(self) -> np.ndarray:
        image = np.full((self.height, self.width, 3), (87, 139, 46), dtype=np.uint8)
        p1 = self._to_pixel(0, 0)
        p2 = self._to_pixel(self.pitch_length, self.pitch_width)
        cv2.rectangle(image, p1, p2, (255, 255, 255), 2)
        
        mid = self._to_pixel(self.pitch_length/2, 0)
        mid2 = self._to_pixel(self.pitch_length/2, self.pitch_width)
        cv2.line(image, mid, mid2, (255, 255, 255), 2)
        
        center = self._to_pixel(self.pitch_length/2, self.pitch_width/2)
        cv2.circle(image, center, int(9.15 * self.scale), (255, 255, 255), 2)
        
        return image
        
    def _to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        px = int(x * self.scale) + self.margin
        py = int(y * self.scale) + self.margin
        return (px, py)
