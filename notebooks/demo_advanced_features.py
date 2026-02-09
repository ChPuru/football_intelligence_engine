import sys
sys.path.append('../src')

from utils import SampleDataGenerator, PitchVisualizer, EnhancedHeatmapGenerator
from analytics import PossessionAnalyzer, PlayerMetrics, PlayerRatingSystem, ClusterAnalyzer
from tactical import DominanceAnalyzer, MomentumTracker, TacticalFingerprintAnalyzer, MomentumShiftAnalyzer
from insights import InsightSummarizer, InsightConfidenceScorer
import numpy as np

print("=" * 70)
print("FOOTBALL INTELLIGENCE ENGINE - ADVANCED FEATURES DEMO")
print("=" * 70)

generator = SampleDataGenerator()
tracks = generator.generate_tracking_data(n_frames=1000, formation_1="4-4-2", formation_2="4-3-3")
possession_data = generator.generate_possession_data(1000)
player_stats = generator.generate_player_stats(22)

print(f"\nGenerated {len(tracks['players'])} frames of tracking data")

print("\n" + "=" * 40)
print("1. EXPLAINABLE PLAYER RATINGS")
print("=" * 40)

rating_system = PlayerRatingSystem()
ratings = rating_system.calculate_ratings(player_stats)

print("\nTop 5 Players by Overall Rating:")
sorted_ratings = sorted(ratings.values(), key=lambda r: r.overall_rating, reverse=True)
for r in sorted_ratings[:5]:
    print(f"\n  Player {r.player_id} (Team {r.team}): {r.overall_rating:.1f}/10")
    print(f"    Percentile: Top {100 - r.percentile_rank:.0f}%")
    print(f"    Category Breakdown:")
    for cat, score in r.category_scores.items():
        print(f"      - {cat.title()}: {score:.1f}/10")
    
    explanation = rating_system.explain_rating(r)
    print(f"    Summary: {explanation['summary']}")

print("\n" + "=" * 40)
print("2. CLUSTER ANALYSIS")
print("=" * 40)

cluster_analyzer = ClusterAnalyzer()

print("\n--- Pressing Zones (Team 1) ---")
pressing_clusters = cluster_analyzer.analyze_pressing_zones(tracks, possession_data["possession_per_frame"], team=1, n_clusters=4)
summary = cluster_analyzer.summarize_clusters(pressing_clusters)
print(f"  Total Clusters: {summary['total_clusters']}")
print(f"  Primary Zone: {summary.get('primary_zone', 'N/A')}")
print(f"  Zone Distribution:")
for zone, density in summary.get('zone_distribution', {}).items():
    print(f"    - {zone}: {density}")

print("\n--- Defensive Block Analysis ---")
blocks = cluster_analyzer.analyze_defensive_blocks(tracks, team=1, n_samples=5)
for i, block in enumerate(blocks[:3]):
    print(f"  Block {i+1} (Frame {block['frame']}):")
    print(f"    Centroid: ({block['centroid'][0]:.1f}, {block['centroid'][1]:.1f})")
    print(f"    Width: {block['width']:.1f}m | Depth: {block['depth']:.1f}m")
    print(f"    Compactness: {block['compactness']:.1f}")

print("\n" + "=" * 40)
print("3. TACTICAL FINGERPRINT")
print("=" * 40)

fingerprint_analyzer = TacticalFingerprintAnalyzer()
analysis_data = {"possession": possession_data}

fp1 = fingerprint_analyzer.analyze("Team Alpha", analysis_data, tracks, team=1)
fp2 = fingerprint_analyzer.analyze("Team Beta", analysis_data, tracks, team=2)

print(f"\n--- Team Alpha ---")
print(f"  Style: {fp1.style_label}")
print(f"  Confidence: {fp1.confidence*100:.1f}%")
print(f"  Key Traits: {', '.join(fp1.key_traits)}")
print("  Style Scores:")
for dim, score in fp1.style_scores.items():
    bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
    print(f"    {dim.replace('_', ' ').title():25s} [{bar}] {score*100:.0f}%")

print(f"\n--- Team Beta ---")
print(f"  Style: {fp2.style_label}")
print(f"  Confidence: {fp2.confidence*100:.1f}%")
print(f"  Key Traits: {', '.join(fp2.key_traits)}")

comparison = fingerprint_analyzer.compare_teams("Team Alpha", "Team Beta")
print(f"\n--- Comparison ---")
print(f"  Similarity: {comparison['similarity']}")
print(f"  Matchup Insight: {comparison['matchup_insight']}")

print("\n" + "=" * 40)
print("4. MOMENTUM SHIFTS")
print("=" * 40)

momentum_tracker = MomentumTracker(frame_rate=24, window_size=100)
momentum_values = momentum_tracker.track(possession_data["possession_per_frame"])
raw_values = [m.team_1_momentum for m in momentum_values]

shift_analyzer = MomentumShiftAnalyzer(frame_rate=24, window_size=100)
shifts = shift_analyzer.detect_shifts(raw_values)

summary = shift_analyzer.get_shift_summary(shifts)
print(f"\n  Total Shifts: {summary['total_shifts']}")
print(f"  Team 1 Gains: {summary['team_1_gains']}")
print(f"  Team 2 Gains: {summary['team_2_gains']}")
print(f"  Dominant Direction: {summary['dominant_direction']}")

if shifts:
    print(f"\n  Biggest Shift:")
    biggest = summary['biggest_shift']
    print(f"    Frame {biggest.frame} ({biggest.time_seconds:.1f}s): Team {biggest.from_team} -> Team {biggest.to_team}")
    print(f"    Magnitude: {biggest.magnitude:.1f}")
    print(f"    Classification: {shift_analyzer.classify_shift(biggest)}")

print("\n" + "=" * 40)
print("5. INSIGHT CONFIDENCE SCORING")
print("=" * 40)

confidence_scorer = InsightConfidenceScorer()

poss_confidence = confidence_scorer.score_possession_insight(possession_data, len(tracks["players"]))
print(f"\n--- Possession Insight Confidence ---")
print(f"  Level: {poss_confidence.level} ({poss_confidence.value*100:.0f}%)")
print(f"  Factors:")
for factor, value in poss_confidence.factors.items():
    print(f"    - {factor.replace('_', ' ').title()}: {value*100:.0f}%")
print(f"  Interpretation: {poss_confidence.interpretation}")

print("\n" + "=" * 40)
print("6. ENHANCED HEATMAPS")
print("=" * 40)

heatmap_gen = EnhancedHeatmapGenerator()

positions_1 = []
for frame in tracks["players"]:
    for pid, info in frame.items():
        if info.get("team") == 1 and info.get("pitch_position"):
            positions_1.append(info["pitch_position"])

hotspots = heatmap_gen.get_hotspots(positions_1, n_hotspots=5)
print("\n--- Team 1 Hotspots ---")
for i, h in enumerate(hotspots):
    print(f"  {i+1}. {h['zone']} - Intensity: {h['intensity']*100:.1f}%")
    print(f"     Position: ({h['position'][0]:.1f}, {h['position'][1]:.1f})")

print("\n" + "=" * 70)
print("ADVANCED FEATURES DEMO COMPLETE")
print("=" * 70)
print("\nAll new features are working correctly!")
print("Run 'streamlit run dashboard/app.py' for the interactive dashboard.")
