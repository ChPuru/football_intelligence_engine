# Football Intelligence & Tactical Insight Engine
# Demo Notebook: Full Analysis Pipeline

"""
This notebook demonstrates the complete analysis pipeline
from video input to tactical insight generation.

Run cells sequentially to see the full workflow.
"""

# %% [markdown]
# ## 1. Setup & Imports

# %%
# Core imports
import sys
sys.path.append('../src')

from vision import Detector, ObjectTracker, TeamClassifier, TacticalProjection
from analytics import PossessionAnalyzer, PlayerMetrics, SpatialAnalysis, EventDetector
from tactical import DominanceAnalyzer, MomentumTracker, WeaknessDetector, FormationAnalyzer
from prediction import MatchPredictor, TeamStrengthModel, PredictionExplainer
from insights import InsightSummarizer, ReportBuilder
from utils import VideoReader, PitchVisualizer

print("All modules imported successfully!")

# %% [markdown]
# ## 2. Load & Process Video

# %%
# Configuration
VIDEO_PATH = "../data/input/sample_match.mp4"
MODEL_PATH = "../models/player_detection_yolov8.pt"

# Initialize components
detector = Detector(model_path=MODEL_PATH, confidence=0.4)
tracker = ObjectTracker()
team_classifier = TeamClassifier()
projection = TacticalProjection()

print("Vision components initialized")

# %%
# Process video (example with simulated data for demo)
# In production, use: VideoReader(VIDEO_PATH)

# Simulated tracking data for demonstration
import numpy as np

def simulate_tracks(n_frames=100):
    """Generate simulated tracking data for demonstration."""
    tracks = {"players": [], "ball": [], "referees": []}
    
    for frame in range(n_frames):
        # Simulate 22 players (11 per team)
        players = {}
        for i in range(22):
            team = 1 if i < 11 else 2
            base_x = 30 + (i % 11) * 5 + np.random.randn() * 2
            base_y = 10 + (i % 5) * 12 + np.random.randn() * 2
            
            players[i] = {
                "bbox": (100, 100, 150, 200),
                "team": team,
                "pitch_position": (base_x, base_y)
            }
        tracks["players"].append(players)
        
        # Simulate ball
        ball_x = 52.5 + np.sin(frame * 0.1) * 30
        ball_y = 34 + np.cos(frame * 0.1) * 20
        tracks["ball"].append({1: {"pitch_position": (ball_x, ball_y)}})
        
        tracks["referees"].append({})
    
    return tracks

tracks = simulate_tracks(500)
print(f"Generated {len(tracks['players'])} frames of tracking data")

# %% [markdown]
# ## 3. Core Analytics

# %%
# Initialize analyzers
possession_analyzer = PossessionAnalyzer(frame_rate=24)
player_metrics = PlayerMetrics(frame_rate=24)

# Run possession analysis
possession_data = possession_analyzer.analyze(tracks)

print(f"Overall Possession: Team 1: {possession_data['overall_possession'][1]:.1f}%, Team 2: {possession_data['overall_possession'][2]:.1f}%")
print(f"Possession changes: {possession_data['possession_changes']}")

# %%
# Add speed/distance to tracks
player_metrics.add_to_tracks(tracks)

# Get player stats
player_stats = player_metrics.get_player_stats(tracks)

print(f"\nPlayer Statistics (Top 5 by distance):")
sorted_players = sorted(player_stats.values(), key=lambda x: x.total_distance_m, reverse=True)[:5]
for stats in sorted_players:
    print(f"  Player {stats.player_id}: {stats.total_distance_m:.0f}m, max speed {stats.max_speed_kmh:.1f} km/h")

# %% [markdown]
# ## 4. Tactical Analysis

# %%
# Initialize tactical analyzers
dominance_analyzer = DominanceAnalyzer()
momentum_tracker = MomentumTracker(frame_rate=24)
weakness_detector = WeaknessDetector(frame_rate=24)
formation_analyzer = FormationAnalyzer()

# Run dominance analysis
dominance = dominance_analyzer.analyze(tracks, possession_data["possession_per_frame"])

print("Dominance Analysis:")
for team in [1, 2]:
    if dominance[team]:
        avg_overall = sum(d.overall for d in dominance[team]) / len(dominance[team])
        print(f"  Team {team}: Avg dominance score {avg_overall:.1f}")

# %%
# Track momentum
events = EventDetector(frame_rate=24).detect_events(tracks, possession_data["possession_per_frame"])
momentum = momentum_tracker.track(possession_data["possession_per_frame"], events)

summary = momentum_tracker.summarize(momentum)
print(f"\nMomentum Summary:")
print(f"  Average momentum: {summary['avg_momentum']:.1f}")
print(f"  Team 1 dominant: {summary['team_1_dominant_pct']:.1f}%")
print(f"  Volatility: {summary['volatility']:.1f}")

# %%
# Detect weaknesses
weaknesses = weakness_detector.analyze(tracks, possession_data["possession_per_frame"])
weakness_summary = weakness_detector.summarize(weaknesses)

print(f"\nWeakness Detection:")
print(f"  Total weaknesses found: {weakness_summary['total_weaknesses']}")
for wtype, count in weakness_summary['by_type'].items():
    print(f"  - {wtype}: {count}")

# %% [markdown]
# ## 5. Match Prediction

# %%
# Initialize prediction model with sample team data
strength_model = TeamStrengthModel()
strength_model.fit_from_dict({
    "Team A": {"scored": 2.1, "conceded": 0.8, "matches": 38},
    "Team B": {"scored": 1.5, "conceded": 1.2, "matches": 38},
    "Team C": {"scored": 1.8, "conceded": 1.0, "matches": 38},
})

predictor = MatchPredictor(strength_model)
prediction = predictor.predict("Team A", "Team B")

print(f"\nMatch Prediction: Team A vs Team B")
print(f"  Team A Win: {prediction.home_win_prob*100:.1f}%")
print(f"  Draw: {prediction.draw_prob*100:.1f}%")
print(f"  Team B Win: {prediction.away_win_prob*100:.1f}%")
print(f"  Most Likely Score: {prediction.most_likely_score[0]}-{prediction.most_likely_score[1]}")

# %%
# Explain prediction
explainer = PredictionExplainer()
explanation = explainer.explain(prediction, strength_model)

print(f"\nPrediction Explanation:")
print(f"  {explanation['summary']}")

# %% [markdown]
# ## 6. Generate Insights

# %%
# Compile all analysis data
analysis_data = {
    "possession": possession_data,
    "dominance": dominance,
    "momentum": momentum,
    "weaknesses": weaknesses,
    "player_stats": player_stats,
    "prediction": prediction
}

# Generate insights
summarizer = InsightSummarizer()
insights = summarizer.generate(analysis_data)

print(f"\n== Tactical Insights ==")
for insight in insights[:5]:
    print(f"\n[{insight.importance.upper()}] {insight.headline}")
    print(f"  {insight.detail}")

# %%
# Build full report
builder = ReportBuilder()
report = builder.build(
    analysis_data,
    insights,
    match_info={"home_team": "Team A", "away_team": "Team B"}
)

print(f"\n== Full Match Report ==")
print(report.to_markdown()[:1500] + "...")

# %% [markdown]
# ## 7. Visualization

# %%
# Create tactical map
viz = PitchVisualizer()
pitch = viz.draw_pitch()

# Draw player positions from last frame
last_frame_positions = {}
for player_id, info in tracks["players"][-1].items():
    if "pitch_position" in info:
        last_frame_positions[player_id] = info["pitch_position"]

viz.draw_players(pitch, last_frame_positions)

# Draw ball
ball_pos = tracks["ball"][-1][1]["pitch_position"]
viz.draw_ball(pitch, ball_pos)

print("Tactical visualization created!")

# To display (if in Jupyter):
# import matplotlib.pyplot as plt
# plt.figure(figsize=(14, 9))
# plt.imshow(cv2.cvtColor(pitch, cv2.COLOR_BGR2RGB))
# plt.axis('off')
# plt.title('Final Frame Tactical View')
# plt.show()

# %% [markdown]
# ## Summary
# 
# This demo showcased the complete Football Intelligence Engine pipeline:
# 
# 1. **Vision Layer**: Object detection, tracking, team classification
# 2. **Analytics Layer**: Possession, player metrics, spatial analysis
# 3. **Tactical Layer**: Dominance, momentum, weakness detection
# 4. **Prediction Layer**: Match outcome prediction with explanations
# 5. **Insights Layer**: Natural language tactical insights
# 
# The engine integrates multiple open-source football analytics approaches
# into a unified, hackathon-ready solution.
