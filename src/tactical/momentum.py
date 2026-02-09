from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class MomentumPoint:
    frame: int
    time_seconds: float
    team_1_momentum: float
    dominant_team: int
    intensity: str


class MomentumTracker:
    def __init__(self, frame_rate: int = 24, window_size: int = 300, smoothing_factor: float = 0.3):
        self.frame_rate = frame_rate
        self.window_size = window_size
        self.smoothing = smoothing_factor
        
    def track(self, possession_per_frame: List[int], events: Optional[List] = None) -> List[MomentumPoint]:
        momentum_history = []
        raw_momentum = self._calculate_raw_momentum(possession_per_frame, events)
        smoothed = self._smooth_momentum(raw_momentum)
        
        for frame, value in enumerate(smoothed):
            momentum_history.append(MomentumPoint(
                frame=frame,
                time_seconds=frame / self.frame_rate,
                team_1_momentum=value,
                dominant_team=1 if value > 0 else 2,
                intensity=self._get_intensity(abs(value))
            ))
            
        return momentum_history
    
    def _calculate_raw_momentum(self, possession: List[int], events: Optional[List]) -> List[float]:
        raw = []
        
        for i in range(len(possession)):
            start = max(0, i - self.window_size)
            window = possession[start:i+1]
            
            if not window:
                raw.append(0)
                continue
            
            team_1_poss = sum(1 for p in window if p == 1)
            poss_ratio = team_1_poss / len(window)
            momentum = (poss_ratio - 0.5) * 200
            
            if events:
                event_boost = self._calculate_event_boost(events, i)
                momentum += event_boost
            
            momentum = max(-100, min(100, momentum))
            raw.append(momentum)
            
        return raw
    
    def _calculate_event_boost(self, events: List, frame: int) -> float:
        boost = 0
        
        for event in events:
            if hasattr(event, 'frame'):
                frames_ago = frame - event.frame
                if 0 <= frames_ago <= self.window_size:
                    decay = 1 - (frames_ago / self.window_size)
                    
                    if hasattr(event, 'event_type'):
                        event_type = str(event.event_type.value) if hasattr(event.event_type, 'value') else str(event.event_type)
                        
                        if event_type == "shot":
                            weight = 15
                        elif event_type == "press":
                            weight = 5
                        elif event_type == "pass":
                            weight = 2
                        else:
                            weight = 1
                        
                        if hasattr(event, 'team'):
                            direction = 1 if event.team == 1 else -1
                            boost += direction * weight * decay
                            
        return boost
    
    def _smooth_momentum(self, raw: List[float]) -> List[float]:
        if not raw:
            return []
            
        smoothed = [raw[0]]
        
        for value in raw[1:]:
            new_value = self.smoothing * value + (1 - self.smoothing) * smoothed[-1]
            smoothed.append(new_value)
            
        return smoothed
    
    def _get_intensity(self, magnitude: float) -> str:
        if magnitude < 20:
            return "low"
        elif magnitude < 50:
            return "medium"
        else:
            return "high"
    
    def get_momentum_shifts(self, momentum: List[MomentumPoint], threshold: float = 30) -> List[Tuple[int, int, int]]:
        shifts = []
        
        for i in range(1, len(momentum)):
            prev = momentum[i-1].team_1_momentum
            curr = momentum[i].team_1_momentum
            
            if prev * curr < 0:
                if abs(curr - prev) >= threshold:
                    from_team = 1 if prev > 0 else 2
                    to_team = 1 if curr > 0 else 2
                    shifts.append((momentum[i].frame, from_team, to_team))
                    
        return shifts
    
    def summarize(self, momentum: List[MomentumPoint]) -> Dict:
        values = [m.team_1_momentum for m in momentum]
        team_1_dominant = sum(1 for v in values if v > 0)
        team_2_dominant = len(values) - team_1_dominant
        
        return {
            "avg_momentum": np.mean(values),
            "max_team_1": max(values),
            "max_team_2": abs(min(values)),
            "team_1_dominant_pct": team_1_dominant / len(values) * 100 if values else 50,
            "team_2_dominant_pct": team_2_dominant / len(values) * 100 if values else 50,
            "volatility": np.std(values)
        }
