from typing import Dict, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from scipy.stats import poisson


@dataclass
class MatchPrediction:
    home_team: str
    away_team: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    expected_home_goals: float
    expected_away_goals: float
    most_likely_score: Tuple[int, int]
    confidence: str


class MatchPredictor:
    MAX_GOALS = 10
    
    def __init__(self, strength_model: "TeamStrengthModel" = None, home_advantage: float = 0.25):
        self.strength_model = strength_model
        self.home_advantage = home_advantage
        
    def predict(self, home_team: str, away_team: str) -> Optional[MatchPrediction]:
        if self.strength_model is None:
            return None
        
        home_attack = self.strength_model.get_attack_strength(home_team)
        home_defense = self.strength_model.get_defense_strength(home_team)
        away_attack = self.strength_model.get_attack_strength(away_team)
        away_defense = self.strength_model.get_defense_strength(away_team)
        
        if any(s is None for s in [home_attack, home_defense, away_attack, away_defense]):
            return None
        
        avg_goals = self.strength_model.average_goals
        
        expected_home = home_attack * away_defense * avg_goals + self.home_advantage
        expected_away = away_attack * home_defense * avg_goals
        
        expected_home = max(0.1, expected_home)
        expected_away = max(0.1, expected_away)
        
        home_win, draw, away_win = self._calculate_outcome_probs(expected_home, expected_away)
        likely_score = self._find_likely_score(expected_home, expected_away)
        
        max_prob = max(home_win, draw, away_win)
        if max_prob > 0.6:
            confidence = "high"
        elif max_prob > 0.4:
            confidence = "medium"
        else:
            confidence = "low"
        
        return MatchPrediction(
            home_team=home_team,
            away_team=away_team,
            home_win_prob=home_win,
            draw_prob=draw,
            away_win_prob=away_win,
            expected_home_goals=expected_home,
            expected_away_goals=expected_away,
            most_likely_score=likely_score,
            confidence=confidence
        )
    
    def _calculate_outcome_probs(self, exp_home: float, exp_away: float) -> Tuple[float, float, float]:
        home_win = 0.0
        draw = 0.0
        away_win = 0.0
        
        for home_goals in range(self.MAX_GOALS):
            for away_goals in range(self.MAX_GOALS):
                prob = poisson.pmf(home_goals, exp_home) * poisson.pmf(away_goals, exp_away)
                
                if home_goals > away_goals:
                    home_win += prob
                elif home_goals == away_goals:
                    draw += prob
                else:
                    away_win += prob
        
        total = home_win + draw + away_win
        if total > 0:
            home_win /= total
            draw /= total
            away_win /= total
        
        return home_win, draw, away_win
    
    def _find_likely_score(self, exp_home: float, exp_away: float) -> Tuple[int, int]:
        max_prob = 0
        likely_score = (0, 0)
        
        for home_goals in range(self.MAX_GOALS):
            for away_goals in range(self.MAX_GOALS):
                prob = poisson.pmf(home_goals, exp_home) * poisson.pmf(away_goals, exp_away)
                
                if prob > max_prob:
                    max_prob = prob
                    likely_score = (home_goals, away_goals)
        
        return likely_score
    
    def predict_points(self, home_team: str, away_team: str) -> Tuple[float, float]:
        prediction = self.predict(home_team, away_team)
        if prediction is None:
            return (0.0, 0.0)
        
        home_points = 3 * prediction.home_win_prob + prediction.draw_prob
        away_points = 3 * prediction.away_win_prob + prediction.draw_prob
        
        return (home_points, away_points)
    
    def simulate_tournament(self, fixtures: list, n_simulations: int = 1000) -> Dict[str, float]:
        team_wins = {}
        
        for _ in range(n_simulations):
            for home, away in fixtures:
                prediction = self.predict(home, away)
                if prediction is None:
                    continue
                
                outcome = np.random.choice(
                    ["home", "draw", "away"],
                    p=[prediction.home_win_prob, prediction.draw_prob, prediction.away_win_prob]
                )
                
                winner = home if outcome == "home" else (away if outcome == "away" else None)
                if winner:
                    team_wins[winner] = team_wins.get(winner, 0) + 1
        
        total = sum(team_wins.values())
        if total > 0:
            team_wins = {k: v / total for k, v in team_wins.items()}
        
        return team_wins
