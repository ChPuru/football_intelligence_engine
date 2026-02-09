import sys
sys.path.append('../src')

from utils import SampleDataGenerator
from prediction import MatchPredictor, TeamStrengthModel, PredictionExplainer
import pandas as pd

print("=" * 60)
print("FOOTBALL INTELLIGENCE ENGINE - MATCH PREDICTION DEMO")
print("=" * 60)

generator = SampleDataGenerator()

print("\n--- GENERATING HISTORICAL DATA ---")
teams = ["Manchester City", "Arsenal", "Liverpool", "Aston Villa", "Tottenham", "Manchester United", "Newcastle", "Brighton", "Chelsea", "West Ham"]
matches_df = generator.generate_match_history(teams, n_matches=500)
print(f"Generated {len(matches_df)} historical matches")
print(f"Teams: {', '.join(teams)}")

print("\n--- FITTING TEAM STRENGTH MODEL ---")
strength_model = TeamStrengthModel()
strength_model.fit(matches_df)
print(f"Model fitted on {len(matches_df)} matches")
print(f"Average goals per match: {strength_model.average_goals:.2f}")

print("\n--- TEAM STRENGTH RANKINGS ---")
print("\nAttack Strength Rankings:")
attack_rankings = strength_model.get_rankings("attack")
for rank, (team, value) in enumerate(attack_rankings[:5], 1):
    print(f"  {rank}. {team}: {value:.3f}")

print("\nDefense Strength Rankings (lower = better):")
defense_rankings = strength_model.get_rankings("defense")
for rank, (team, value) in enumerate(defense_rankings[:5], 1):
    strength = strength_model.get_defense_strength(team)
    print(f"  {rank}. {team}: {strength:.3f}")

print("\nOverall Team Comparison:")
overall = strength_model.get_rankings("overall")
for team, value in overall[:5]:
    s = strength_model.get_team_strength(team)
    print(f"  {team}: Attack {s.attack_strength:.2f} | Defense {s.defense_strength:.2f} | Overall {value:.2f}")

print("\n" + "-" * 40)
print("MATCH PREDICTIONS")
print("-" * 40)

predictor = MatchPredictor(strength_model, home_advantage=0.3)

matches_to_predict = [("Manchester City", "Arsenal"), ("Liverpool", "Manchester United"), ("Chelsea", "Tottenham"), ("Newcastle", "Brighton")]

for home, away in matches_to_predict:
    pred = predictor.predict(home, away)
    if pred:
        print(f"\n{home} vs {away}:")
        print(f"  Home Win: {pred.home_win_prob * 100:.1f}%")
        print(f"  Draw: {pred.draw_prob * 100:.1f}%")
        print(f"  Away Win: {pred.away_win_prob * 100:.1f}%")
        print(f"  Expected Goals: {pred.expected_home_goals:.2f} - {pred.expected_away_goals:.2f}")
        print(f"  Most Likely Score: {pred.most_likely_score[0]}-{pred.most_likely_score[1]}")
        print(f"  Confidence: {pred.confidence.upper()}")

print("\n" + "-" * 40)
print("PREDICTION EXPLANATIONS")
print("-" * 40)

explainer = PredictionExplainer()

for home, away in matches_to_predict[:2]:
    pred = predictor.predict(home, away)
    if pred:
        explanation = explainer.explain(pred, strength_model)
        print(f"\n{home} vs {away} - Explanation:")
        print(f"  Summary: {explanation['summary']}")
        print("\n  Key Factors:")
        for contrib in explanation["contributions"][:3]:
            direction = "+" if contrib.contribution > 0 else ""
            print(f"    - {contrib.feature_name}: {direction}{contrib.contribution:.2f}")
            print(f"      {contrib.description}")

print("\n" + "-" * 40)
print("TOURNAMENT SIMULATION")
print("-" * 40)

print("\nSimulating 1000 mini-league scenarios...")
fixtures = [(t1, t2) for i, t1 in enumerate(teams[:6]) for t2 in teams[:6] if t1 != t2]
results = predictor.simulate_tournament(fixtures[:20], n_simulations=1000)
print("\nWin Probability by Team:")
for team, prob in sorted(results.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"  {team}: {prob * 100:.1f}%")

print("\n" + "-" * 40)
print("HEAD-TO-HEAD COMPARISON")
print("-" * 40)

comparison = explainer.compare_teams("Manchester City", "Arsenal", strength_model)
if "error" not in comparison:
    print(f"\n{comparison['teams'][0]} vs {comparison['teams'][1]}:")
    for metric, values in comparison["metrics"].items():
        print(f"  {metric.title()}: {values[0]:.2f} vs {values[1]:.2f}")

print("\n" + "=" * 60)
print("PREDICTION DEMO COMPLETE")
print("=" * 60)
