import sys
sys.path.append('../src')

from utils import SampleDataGenerator, PitchVisualizer
from analytics import PossessionAnalyzer, PlayerMetrics, SpatialAnalysis, EventDetector
from tactical import DominanceAnalyzer, MomentumTracker, WeaknessDetector, FormationAnalyzer
from insights import InsightSummarizer, ReportBuilder
import numpy as np

print("=" * 60)
print("FOOTBALL INTELLIGENCE ENGINE - TRACKING ANALYSIS DEMO")
print("=" * 60)

generator = SampleDataGenerator()
tracks = generator.generate_tracking_data(n_frames=500, formation_1="4-4-2", formation_2="4-3-3")
print(f"Generated {len(tracks['players'])} frames of tracking data")
print(f"  - Team 1: 11 players in 4-4-2 formation")
print(f"  - Team 2: 11 players in 4-3-3 formation")

print("\n--- POSSESSION ANALYSIS ---")
possession_analyzer = PossessionAnalyzer(frame_rate=24)
possession_data = generator.generate_possession_data(500)
print(f"Team 1 Possession: {possession_data['overall_possession'][1]:.1f}%")
print(f"Team 2 Possession: {possession_data['overall_possession'][2]:.1f}%")
print(f"Possession Changes: {possession_data['possession_changes']}")

print("\n--- PLAYER METRICS ---")
player_stats = generator.generate_player_stats(22)
top_runners = sorted(player_stats.values(), key=lambda x: x.total_distance_m, reverse=True)[:5]
print("Top 5 Players by Distance:")
for p in top_runners:
    print(f"  Player {p.player_id} (Team {p.team}): {p.total_distance_m:.0f}m | Max Speed: {p.max_speed_kmh:.1f} km/h")

print("\n--- SPATIAL ANALYSIS ---")
spatial = SpatialAnalysis()
for frame_idx in [0, 250, 499]:
    team_1_positions = [(info["pitch_position"]) for info in tracks["players"][frame_idx].values() if info["team"] == 1]
    team_2_positions = [(info["pitch_position"]) for info in tracks["players"][frame_idx].values() if info["team"] == 2]
    shape_1 = spatial.get_team_shape(team_1_positions)
    shape_2 = spatial.get_team_shape(team_2_positions)
    if shape_1 and shape_2:
        print(f"Frame {frame_idx}:")
        print(f"  Team 1 - Spread X: {shape_1.spread_x:.1f}m, Y: {shape_1.spread_y:.1f}m")
        print(f"  Team 2 - Spread X: {shape_2.spread_x:.1f}m, Y: {shape_2.spread_y:.1f}m")

print("\n--- TACTICAL VISUALIZATION ---")
viz = PitchVisualizer()
pitch = viz.draw_pitch()
final_positions = {pid: info["pitch_position"] for pid, info in tracks["players"][-1].items()}
viz.draw_players(pitch, final_positions)
ball_pos = tracks["ball"][-1][1]["pitch_position"]
viz.draw_ball(pitch, ball_pos)
print(f"Tactical map generated ({viz.image_width}x{viz.image_height} pixels)")

print("\n--- INSIGHTS GENERATION ---")
analysis_data = {"possession": possession_data, "player_stats": player_stats}
summarizer = InsightSummarizer()
insights = summarizer.generate(analysis_data)
print(f"Generated {len(insights)} tactical insights:")
for insight in insights[:3]:
    print(f"  [{insight.importance.upper()}] {insight.headline}")

print("\n--- REPORT BUILDING ---")
builder = ReportBuilder()
report = builder.build(analysis_data, insights, match_info={"home_team": "Team Alpha", "away_team": "Team Beta"})
print(f"Report: {report.title}")
print(f"Sections: {len(report.sections)}")
for section in report.sections:
    print(f"  - {section.title}")

print("\n" + "=" * 60)
print("TRACKING DEMO COMPLETE")
print("=" * 60)
