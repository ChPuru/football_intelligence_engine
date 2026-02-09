from typing import Dict, List
from dataclasses import dataclass


@dataclass
class FeatureContribution:
    feature_name: str
    value: float
    contribution: float
    description: str


class PredictionExplainer:
    def __init__(self, n_features: int = 10):
        self.n_features = n_features
        
    def explain(self, prediction: "MatchPrediction", strength_model: "TeamStrengthModel") -> Dict:
        contributions = []
        
        home_strength = strength_model.get_team_strength(prediction.home_team)
        away_strength = strength_model.get_team_strength(prediction.away_team)
        
        if home_strength is None or away_strength is None:
            return {"error": "Team data not available"}
        
        contributions.append(FeatureContribution(
            feature_name="Home Advantage",
            value=1.0,
            contribution=0.25,
            description="Playing at home provides statistical advantage"
        ))
        
        attack_diff = home_strength.attack_strength - away_strength.attack_strength
        contributions.append(FeatureContribution(
            feature_name="Attack Strength Difference",
            value=attack_diff,
            contribution=attack_diff * 0.5,
            description=f"{prediction.home_team} attack: {home_strength.attack_strength:.2f} vs {prediction.away_team}: {away_strength.attack_strength:.2f}"
        ))
        
        defense_diff = away_strength.defense_strength - home_strength.defense_strength
        contributions.append(FeatureContribution(
            feature_name="Defense Strength Difference",
            value=defense_diff,
            contribution=defense_diff * 0.3,
            description=f"{prediction.home_team} defense: {home_strength.defense_strength:.2f} vs {prediction.away_team}: {away_strength.defense_strength:.2f}"
        ))
        
        exp_diff = home_strength.matches_played - away_strength.matches_played
        contributions.append(FeatureContribution(
            feature_name="Experience",
            value=exp_diff,
            contribution=exp_diff * 0.01,
            description=f"{prediction.home_team}: {home_strength.matches_played} matches vs {prediction.away_team}: {away_strength.matches_played}"
        ))
        
        contributions.sort(key=lambda x: abs(x.contribution), reverse=True)
        
        return {
            "prediction": prediction,
            "contributions": contributions[:self.n_features],
            "summary": self._generate_summary(prediction, contributions)
        }
    
    def _generate_summary(self, prediction: "MatchPrediction", contributions: List[FeatureContribution]) -> str:
        if prediction.home_win_prob > prediction.away_win_prob:
            favorite = prediction.home_team
            favorite_prob = prediction.home_win_prob
        elif prediction.away_win_prob > prediction.home_win_prob:
            favorite = prediction.away_team
            favorite_prob = prediction.away_win_prob
        else:
            return "This match is too close to call, with both teams having equal chances."
        
        top_factor = contributions[0] if contributions else None
        summary = f"{favorite} is favored to win ({favorite_prob*100:.1f}% probability). "
        
        if top_factor:
            direction = "home" if top_factor.contribution > 0 else "away"
            summary += f"The main factor is {top_factor.feature_name.lower()}, which favors the {direction} team."
        
        return summary
    
    def visualize_contributions(self, contributions: List[FeatureContribution]) -> Dict:
        return {
            "labels": [c.feature_name for c in contributions],
            "values": [c.contribution for c in contributions],
            "colors": ["green" if c.contribution > 0 else "red" for c in contributions],
            "descriptions": [c.description for c in contributions]
        }
    
    def compare_teams(self, team1: str, team2: str, strength_model: "TeamStrengthModel") -> Dict:
        s1 = strength_model.get_team_strength(team1)
        s2 = strength_model.get_team_strength(team2)
        
        if s1 is None or s2 is None:
            return {"error": "Team data not available"}
        
        return {
            "teams": [team1, team2],
            "metrics": {
                "attack": [s1.attack_strength, s2.attack_strength],
                "defense": [s1.defense_strength, s2.defense_strength],
                "experience": [s1.matches_played, s2.matches_played],
                "overall": [
                    s1.attack_strength / s1.defense_strength if s1.defense_strength > 0 else s1.attack_strength,
                    s2.attack_strength / s2.defense_strength if s2.defense_strength > 0 else s2.attack_strength
                ]
            }
        }
