import sys
sys.path.append('../src')

from utils import SampleDataGenerator
from tactical import DominanceAnalyzer, MomentumTracker, WeaknessDetector, FormationAnalyzer
import numpy as np

print("=" * 60)
print("FOOTBALL INTELLIGENCE ENGINE - TACTICAL ANALYSIS DEMO")
print("=" * 60)

generator = SampleDataGenerator()
tracks = generator.generate_tracking_data(n_frames=1000, formation_1="4-3-3", formation_2="4-4-2")
possession_data = generator.generate_possession_data(1000)

print(f"\nMatch Length: {1000 / 24:.1f} seconds ({1000} frames)")
print(f"Possession: Team 1 {possession_data['overall_possession'][1]:.1f}% | Team 2 {possession_data['overall_possession'][2]:.1f}%")

print("\n" + "-" * 40)
print("DOMINANCE ANALYSIS")
print("-" * 40)

dominance_analyzer = DominanceAnalyzer()
dominance = dominance_analyzer.analyze(tracks, possession_data["possession_per_frame"], window_frames=250)

for team in [1, 2]:
    if dominance[team]:
        print(f"\nTeam {team} Dominance Scores:")
        for i, score in enumerate(dominance[team]):
            print(f"  Window {i+1}: Territorial={score.territorial:.1f}% | Possession={score.possession:.1f}% | Pressing={score.pressing:.1f}% | Overall={score.overall:.1f}")

print("\n" + "-" * 40)
print("MOMENTUM TRACKING")
print("-" * 40)

momentum_tracker = MomentumTracker(frame_rate=24, window_size=200)
momentum = momentum_tracker.track(possession_data["possession_per_frame"])
summary = momentum_tracker.summarize(momentum)

print(f"Average Momentum Score: {summary['avg_momentum']:.1f} (positive = Team 1 dominant)")
print(f"Team 1 Dominant: {summary['team_1_dominant_pct']:.1f}% of the time")
print(f"Team 2 Dominant: {summary['team_2_dominant_pct']:.1f}% of the time")
print(f"Volatility (Std Dev): {summary['volatility']:.1f}")
print(f"Max Team 1 Momentum: +{summary['max_team_1']:.1f}")
print(f"Max Team 2 Momentum: +{summary['max_team_2']:.1f}")

shifts = momentum_tracker.get_momentum_shifts(momentum, threshold=20)
print(f"\nMomentum Shifts Detected: {len(shifts)}")
for shift in shifts[:5]:
    frame, from_team, to_team = shift
    print(f"  Frame {frame} ({frame/24:.1f}s): Team {from_team} -> Team {to_team}")

print("\n" + "-" * 40)
print("WEAKNESS DETECTION")
print("-" * 40)

weakness_detector = WeaknessDetector(frame_rate=24)
weaknesses = weakness_detector.analyze(tracks, possession_data["possession_per_frame"])
weakness_summary = weakness_detector.summarize(weaknesses)

print(f"Total Weaknesses Detected: {weakness_summary['total_weaknesses']}")
print(f"Average Severity: {weakness_summary['avg_severity']:.1f}%")
print("\nBreakdown by Type:")
for wtype, count in weakness_summary["by_type"].items():
    print(f"  {wtype.replace('_', ' ').title()}: {count}")
print("\nBreakdown by Team:")
for team, count in weakness_summary["by_team"].items():
    print(f"  Team {team}: {count} weaknesses")

print("\n" + "-" * 40)
print("FORMATION RECOGNITION")
print("-" * 40)

formation_analyzer = FormationAnalyzer()

for team in [1, 2]:
    formations = formation_analyzer.analyze_over_time(tracks, team, sample_interval=100)
    if formations:
        print(f"\nTeam {team} Formation Analysis:")
        total = sum(formations.values())
        for formation, count in sorted(formations.items(), key=lambda x: x[1], reverse=True):
            pct = count / total * 100
            print(f"  {formation}: {pct:.1f}% ({count} samples)")

team_1_positions = [(info["pitch_position"]) for info in tracks["players"][500].items() if info["team"] == 1]
if len(team_1_positions) == 10:
    match = formation_analyzer.detect(team_1_positions)
    if match:
        print(f"\nTeam 1 Formation at Frame 500: {match.formation} (confidence: {match.confidence:.1f}%)")
        print("Position Assignments:")
        for player_idx, position in list(match.player_assignments.items())[:5]:
            print(f"  Player {player_idx}: {position}")

print("\n" + "=" * 60)
print("TACTICAL DEMO COMPLETE")
print("=" * 60)
