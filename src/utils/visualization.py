from typing import Dict, List, Tuple
import numpy as np
import cv2


class PitchVisualizer:
    COLORS = {
        "grass": (87, 139, 46),
        "lines": (255, 255, 255),
        "team_1": (66, 66, 255),
        "team_2": (255, 66, 66),
        "ball": (0, 255, 255),
        "referee": (255, 255, 0)
    }
    
    def __init__(self, pitch_length: float = 105.0, pitch_width: float = 68.0, scale: float = 10.0, margin: int = 50):
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        self.scale = scale
        self.margin = margin
        self.image_width = int(pitch_length * scale) + 2 * margin
        self.image_height = int(pitch_width * scale) + 2 * margin
        
    def draw_pitch(self) -> np.ndarray:
        image = np.full((self.image_height, self.image_width, 3), self.COLORS["grass"], dtype=np.uint8)
        self._draw_rectangle(image, 0, 0, self.pitch_length, self.pitch_width)
        self._draw_line(image, self.pitch_length/2, 0, self.pitch_length/2, self.pitch_width)
        self._draw_circle(image, self.pitch_length/2, self.pitch_width/2, 9.15)
        self._draw_rectangle(image, 0, (self.pitch_width-40.32)/2, 16.5, 40.32)
        self._draw_rectangle(image, self.pitch_length-16.5, (self.pitch_width-40.32)/2, 16.5, 40.32)
        self._draw_rectangle(image, 0, (self.pitch_width-18.32)/2, 5.5, 18.32)
        self._draw_rectangle(image, self.pitch_length-5.5, (self.pitch_width-18.32)/2, 5.5, 18.32)
        return image
    
    def draw_players(self, image: np.ndarray, player_positions: Dict[int, Tuple[float, float]], team_colors: Dict[int, Tuple[int, int, int]] = None):
        for player_id, pos in player_positions.items():
            color = self.COLORS["team_1"] if player_id % 2 == 0 else self.COLORS["team_2"]
            if team_colors and player_id in team_colors:
                color = team_colors[player_id]
            px, py = self._to_pixel(pos[0], pos[1])
            cv2.circle(image, (px, py), 8, color, -1)
            cv2.circle(image, (px, py), 8, (0, 0, 0), 1)
            
    def draw_ball(self, image: np.ndarray, position: Tuple[float, float]):
        px, py = self._to_pixel(position[0], position[1])
        cv2.circle(image, (px, py), 6, self.COLORS["ball"], -1)
        cv2.circle(image, (px, py), 6, (0, 0, 0), 2)
        
    def draw_trail(self, image: np.ndarray, positions: List[Tuple[float, float]], color: Tuple[int, int, int] = (100, 100, 255)):
        if len(positions) < 2:
            return
        points = np.array([self._to_pixel(p[0], p[1]) for p in positions])
        cv2.polylines(image, [points], False, color, 2)
        
    def annotate_frame(self, frame: np.ndarray, tracks: Dict[str, Dict], team_colors: Dict[int, Tuple[int, int, int]] = None) -> np.ndarray:
        annotated = frame.copy()
        for player_id, info in tracks.get("players", {}).items():
            bbox = info.get("bbox")
            if bbox is None:
                continue
            team = info.get("team", 1)
            color = team_colors.get(team, self.COLORS[f"team_{team}"]) if team_colors else self.COLORS.get(f"team_{team}", (0, 255, 0))
            x_center = int((bbox[0] + bbox[2]) / 2)
            y_bottom = int(bbox[3])
            width = int((bbox[2] - bbox[0]) / 2)
            cv2.ellipse(annotated, (x_center, y_bottom), (width, int(width * 0.35)), 0, -45, 235, color, 2)
            cv2.putText(annotated, str(player_id), (x_center - 10, y_bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        for ball_id, info in tracks.get("ball", {}).items():
            bbox = info.get("bbox")
            if bbox:
                x = int((bbox[0] + bbox[2]) / 2)
                y = int(bbox[1])
                cv2.drawContours(annotated, [np.array([[x, y], [x-10, y-20], [x+10, y-20]])], 0, (0, 255, 0), -1)
        return annotated
    
    def _to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        px = int(x * self.scale) + self.margin
        py = int(y * self.scale) + self.margin
        return (px, py)
    
    def _draw_rectangle(self, image: np.ndarray, x: float, y: float, w: float, h: float):
        p1 = self._to_pixel(x, y)
        p2 = self._to_pixel(x + w, y + h)
        cv2.rectangle(image, p1, p2, self.COLORS["lines"], 2)
        
    def _draw_line(self, image: np.ndarray, x1: float, y1: float, x2: float, y2: float):
        p1 = self._to_pixel(x1, y1)
        p2 = self._to_pixel(x2, y2)
        cv2.line(image, p1, p2, self.COLORS["lines"], 2)
        
    def _draw_circle(self, image: np.ndarray, x: float, y: float, radius: float):
        center = self._to_pixel(x, y)
        r = int(radius * self.scale)
        cv2.circle(image, center, r, self.COLORS["lines"], 2)
