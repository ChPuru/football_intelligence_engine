from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import numpy as np


class EventType(Enum):
    PASS = "pass"
    SHOT = "shot"
    PRESS = "press"
    TACKLE = "tackle"
    POSSESSION_CHANGE = "possession_change"


@dataclass
class GameEvent:
    event_type: EventType
    frame: int
    time_seconds: float
    team: int
    player_id: Optional[int]
    start_position: Tuple[float, float]
    end_position: Optional[Tuple[float, float]]
    success: Optional[bool] = None


class EventDetector:
    PASS_SPEED_THRESHOLD = 5.0
    SHOT_ZONE_X = 83.0
    PRESS_DISTANCE = 3.0
    
    def __init__(
        self,
        frame_rate: int = 24,
        pitch_length: float = 105.0,
        pitch_width: float = 68.0
    ):
        self.frame_rate = frame_rate
        self.pitch_length = pitch_length
        self.pitch_width = pitch_width
        
    def detect_events(self, tracks: Dict[str, List[Dict]], possession_per_frame: List[int]) -> List[GameEvent]:
        events = []
        events.extend(self._detect_possession_changes(possession_per_frame))
        events.extend(self._detect_passes(tracks, possession_per_frame))
        events.extend(self._detect_shots(tracks, possession_per_frame))
        events.extend(self._detect_presses(tracks, possession_per_frame))
        events.sort(key=lambda e: e.frame)
        return events
    
    def _detect_possession_changes(self, possession: List[int]) -> List[GameEvent]:
        events = []
        for i in range(1, len(possession)):
            if possession[i] != possession[i-1]:
                events.append(GameEvent(
                    event_type=EventType.POSSESSION_CHANGE,
                    frame=i,
                    time_seconds=i / self.frame_rate,
                    team=possession[i],
                    player_id=None,
                    start_position=(0, 0),
                    end_position=None
                ))
        return events
    
    def _detect_passes(self, tracks: Dict[str, List[Dict]], possession: List[int]) -> List[GameEvent]:
        events = []
        ball_tracks = tracks["ball"]
        
        for i in range(1, len(ball_tracks) - 1):
            if 1 not in ball_tracks[i]:
                continue
                
            curr_pos = ball_tracks[i][1].get("pitch_position")
            if curr_pos is None:
                continue
            
            future_frame = min(i + 10, len(ball_tracks) - 1)
            if 1 not in ball_tracks[future_frame]:
                continue
                
            future_pos = ball_tracks[future_frame][1].get("pitch_position")
            if future_pos is None:
                continue
            
            distance = np.sqrt((future_pos[0] - curr_pos[0]) ** 2 + (future_pos[1] - curr_pos[1]) ** 2)
            time_elapsed = (future_frame - i) / self.frame_rate
            speed = distance / time_elapsed if time_elapsed > 0 else 0
            
            if speed > self.PASS_SPEED_THRESHOLD:
                if possession[i] == possession[future_frame]:
                    events.append(GameEvent(
                        event_type=EventType.PASS,
                        frame=i,
                        time_seconds=i / self.frame_rate,
                        team=possession[i],
                        player_id=None,
                        start_position=curr_pos,
                        end_position=future_pos,
                        success=True
                    ))
        return events
    
    def _detect_shots(self, tracks: Dict[str, List[Dict]], possession: List[int]) -> List[GameEvent]:
        events = []
        ball_tracks = tracks["ball"]
        
        for i in range(len(ball_tracks)):
            if 1 not in ball_tracks[i]:
                continue
                
            pos = ball_tracks[i][1].get("pitch_position")
            if pos is None:
                continue
            
            team = possession[i] if i < len(possession) else 1
            
            if team == 1 and pos[0] > self.SHOT_ZONE_X:
                if i > 0 and 1 in ball_tracks[i-1]:
                    prev_pos = ball_tracks[i-1][1].get("pitch_position")
                    if prev_pos and prev_pos[0] < pos[0]:
                        events.append(GameEvent(
                            event_type=EventType.SHOT,
                            frame=i,
                            time_seconds=i / self.frame_rate,
                            team=team,
                            player_id=None,
                            start_position=pos,
                            end_position=(self.pitch_length, self.pitch_width / 2)
                        ))
            elif team == 2 and pos[0] < (self.pitch_length - self.SHOT_ZONE_X):
                if i > 0 and 1 in ball_tracks[i-1]:
                    prev_pos = ball_tracks[i-1][1].get("pitch_position")
                    if prev_pos and prev_pos[0] > pos[0]:
                        events.append(GameEvent(
                            event_type=EventType.SHOT,
                            frame=i,
                            time_seconds=i / self.frame_rate,
                            team=team,
                            player_id=None,
                            start_position=pos,
                            end_position=(0, self.pitch_width / 2)
                        ))
        return events
    
    def _detect_presses(self, tracks: Dict[str, List[Dict]], possession: List[int]) -> List[GameEvent]:
        events = []
        
        for i, player_frame in enumerate(tracks["players"]):
            if 1 not in tracks["ball"][i]:
                continue
                
            ball_pos = tracks["ball"][i][1].get("pitch_position")
            if ball_pos is None:
                continue
            
            possessing_team = possession[i] if i < len(possession) else 1
            press_count = 0
            
            for player_id, info in player_frame.items():
                if info.get("team") == possessing_team:
                    continue
                    
                player_pos = info.get("pitch_position")
                if player_pos is None:
                    continue
                    
                distance = np.sqrt((player_pos[0] - ball_pos[0]) ** 2 + (player_pos[1] - ball_pos[1]) ** 2)
                if distance < self.PRESS_DISTANCE:
                    press_count += 1
            
            if press_count >= 2:
                events.append(GameEvent(
                    event_type=EventType.PRESS,
                    frame=i,
                    time_seconds=i / self.frame_rate,
                    team=3 - possessing_team,
                    player_id=None,
                    start_position=ball_pos,
                    end_position=None
                ))
        return events
    
    def summarize_events(self, events: List[GameEvent]) -> Dict:
        summary = {"total_events": len(events), "by_type": {}, "by_team": {1: 0, 2: 0}}
        
        for event_type in EventType:
            count = sum(1 for e in events if e.event_type == event_type)
            summary["by_type"][event_type.value] = count
        
        for event in events:
            if event.team in summary["by_team"]:
                summary["by_team"][event.team] += 1
                
        return summary
