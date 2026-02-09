from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np


@dataclass
class TeamStrength:
    team_name: str
    attack_strength: float
    defense_strength: float
    matches_played: int


class TeamStrengthModel:
    def __init__(self, historical_weight: float = 0.7, form_weight: float = 0.3, form_matches: int = 5):
        self.historical_weight = historical_weight
        self.form_weight = form_weight
        self.form_matches = form_matches
        self.team_strengths: Dict[str, TeamStrength] = {}
        self.average_goals: float = 1.5
        self.is_fitted: bool = False
        
    def fit(self, matches: pd.DataFrame):
        team_stats = {}
        
        for _, row in matches.iterrows():
            home = row.get('home_team') or row.get('HomeTeam')
            away = row.get('away_team') or row.get('AwayTeam')
            home_goals = row.get('home_goals') or row.get('HomeGoals') or row.get('gf', 0)
            away_goals = row.get('away_goals') or row.get('AwayGoals') or row.get('ga', 0)
            
            if home is None or away is None:
                continue
            
            home_goals = 0 if pd.isna(home_goals) else int(home_goals)
            away_goals = 0 if pd.isna(away_goals) else int(away_goals)
            
            for team in [home, away]:
                if team not in team_stats:
                    team_stats[team] = {'scored': [], 'conceded': [], 'matches': 0}
            
            team_stats[home]['scored'].append(home_goals)
            team_stats[home]['conceded'].append(away_goals)
            team_stats[home]['matches'] += 1
            
            team_stats[away]['scored'].append(away_goals)
            team_stats[away]['conceded'].append(home_goals)
            team_stats[away]['matches'] += 1
        
        all_goals = []
        for stats in team_stats.values():
            all_goals.extend(stats['scored'])
        
        self.average_goals = np.mean(all_goals) if all_goals else 1.5
        
        for team, stats in team_stats.items():
            avg_scored = np.mean(stats['scored']) if stats['scored'] else self.average_goals
            avg_conceded = np.mean(stats['conceded']) if stats['conceded'] else self.average_goals
            
            attack = avg_scored / self.average_goals if self.average_goals > 0 else 1.0
            defense = avg_conceded / self.average_goals if self.average_goals > 0 else 1.0
            
            self.team_strengths[team] = TeamStrength(
                team_name=team,
                attack_strength=attack,
                defense_strength=defense,
                matches_played=stats['matches']
            )
        
        self.is_fitted = True
        
    def fit_from_dict(self, team_data: Dict[str, Dict]):
        all_scored = [d['scored'] for d in team_data.values()]
        self.average_goals = np.mean(all_scored) if all_scored else 1.5
        
        for team, data in team_data.items():
            attack = data['scored'] / self.average_goals if self.average_goals > 0 else 1.0
            defense = data['conceded'] / self.average_goals if self.average_goals > 0 else 1.0
            
            self.team_strengths[team] = TeamStrength(
                team_name=team,
                attack_strength=attack,
                defense_strength=defense,
                matches_played=data.get('matches', 0)
            )
        
        self.is_fitted = True
    
    def get_attack_strength(self, team: str) -> Optional[float]:
        if team in self.team_strengths:
            return self.team_strengths[team].attack_strength
        return None
    
    def get_defense_strength(self, team: str) -> Optional[float]:
        if team in self.team_strengths:
            return self.team_strengths[team].defense_strength
        return None
    
    def get_team_strength(self, team: str) -> Optional[TeamStrength]:
        return self.team_strengths.get(team)
    
    def get_all_teams(self) -> List[str]:
        return list(self.team_strengths.keys())
    
    def get_rankings(self, metric: str = "attack") -> List[Tuple[str, float]]:
        rankings = []
        
        for team, strength in self.team_strengths.items():
            if metric == "attack":
                value = strength.attack_strength
            elif metric == "defense":
                value = 1 / strength.defense_strength if strength.defense_strength > 0 else 0
            else:
                value = strength.attack_strength / strength.defense_strength if strength.defense_strength > 0 else strength.attack_strength
            
            rankings.append((team, value))
        
        return sorted(rankings, key=lambda x: x[1], reverse=True)
    
    def to_dataframe(self) -> pd.DataFrame:
        data = []
        for team, strength in self.team_strengths.items():
            data.append({
                'team': team,
                'attack': strength.attack_strength,
                'defense': strength.defense_strength,
                'matches': strength.matches_played
            })
        return pd.DataFrame(data)
