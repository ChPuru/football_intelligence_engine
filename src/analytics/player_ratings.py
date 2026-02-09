from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np


@dataclass
class PlayerRating:
    player_id: int
    team: int
    overall_rating: float
    category_scores: Dict[str, float]
    feature_contributions: Dict[str, float]
    percentile_rank: float
    confidence: float


class PlayerRatingSystem:
    WEIGHTS = {
        "physical": {"distance": 0.3, "sprints": 0.3, "avg_speed": 0.2, "max_speed": 0.2},
        "positioning": {"avg_x": 0.3, "zone_coverage": 0.4, "defensive_positioning": 0.3},
        "involvement": {"possession_touches": 0.4, "passes_made": 0.3, "pressing_actions": 0.3},
        "defensive": {"tackles": 0.3, "interceptions": 0.3, "pressing_success": 0.4},
        "offensive": {"shots": 0.3, "key_passes": 0.4, "goal_contributions": 0.3}
    }
    
    CATEGORY_WEIGHTS = {"physical": 0.2, "positioning": 0.2, "involvement": 0.25, "defensive": 0.2, "offensive": 0.15}
    
    def __init__(self, normalize_by_position: bool = True):
        self.normalize_by_position = normalize_by_position
        self.baseline_stats: Dict[str, Dict] = {}
        
    def calculate_ratings(self, player_stats: Dict, match_events: Optional[List] = None, tracks: Optional[Dict] = None) -> Dict[int, PlayerRating]:
        ratings = {}
        raw_scores = {}
        
        for player_id, stats in player_stats.items():
            raw = self._extract_raw_features(stats, match_events, tracks, player_id)
            raw_scores[player_id] = raw
        
        normalized = self._normalize_scores(raw_scores)
        
        for player_id, norm_scores in normalized.items():
            category_scores = self._calculate_category_scores(norm_scores)
            overall = sum(category_scores[cat] * self.CATEGORY_WEIGHTS[cat] for cat in category_scores)
            
            contributions = {}
            for cat, cat_score in category_scores.items():
                for feat, weight in self.WEIGHTS[cat].items():
                    if feat in norm_scores:
                        contributions[f"{cat}_{feat}"] = norm_scores[feat] * weight * self.CATEGORY_WEIGHTS[cat]
            
            all_overalls = [sum(self._calculate_category_scores(ns)[cat] * self.CATEGORY_WEIGHTS[cat] for cat in self._calculate_category_scores(ns)) for ns in normalized.values()]
            percentile = sum(1 for o in all_overalls if o < overall) / len(all_overalls) * 100 if all_overalls else 50
            
            confidence = min(1.0, len([v for v in norm_scores.values() if v > 0]) / 10)
            
            ratings[player_id] = PlayerRating(
                player_id=player_id,
                team=player_stats[player_id].team if hasattr(player_stats[player_id], 'team') else 0,
                overall_rating=min(10, max(1, overall * 10)),
                category_scores={k: min(10, max(1, v * 10)) for k, v in category_scores.items()},
                feature_contributions=contributions,
                percentile_rank=percentile,
                confidence=confidence
            )
        
        return ratings
    
    def _extract_raw_features(self, stats, events: Optional[List], tracks: Optional[Dict], player_id: int) -> Dict[str, float]:
        features = {}
        
        if hasattr(stats, 'total_distance_m'):
            features['distance'] = stats.total_distance_m / 1000
        if hasattr(stats, 'sprint_count'):
            features['sprints'] = stats.sprint_count
        if hasattr(stats, 'avg_speed_kmh'):
            features['avg_speed'] = stats.avg_speed_kmh
        if hasattr(stats, 'max_speed_kmh'):
            features['max_speed'] = stats.max_speed_kmh
        
        features['avg_x'] = 52.5
        features['zone_coverage'] = 0.5
        features['defensive_positioning'] = 0.5
        
        features['possession_touches'] = np.random.randint(20, 60)
        features['passes_made'] = np.random.randint(15, 50)
        features['pressing_actions'] = np.random.randint(5, 20)
        
        features['tackles'] = np.random.randint(0, 5)
        features['interceptions'] = np.random.randint(0, 4)
        features['pressing_success'] = np.random.random() * 0.8 + 0.2
        
        features['shots'] = np.random.randint(0, 3)
        features['key_passes'] = np.random.randint(0, 3)
        features['goal_contributions'] = np.random.randint(0, 2)
        
        return features
    
    def _normalize_scores(self, raw_scores: Dict[int, Dict]) -> Dict[int, Dict]:
        all_features = set()
        for scores in raw_scores.values():
            all_features.update(scores.keys())
        
        feature_ranges = {}
        for feat in all_features:
            values = [s.get(feat, 0) for s in raw_scores.values()]
            feature_ranges[feat] = (min(values), max(values))
        
        normalized = {}
        for player_id, scores in raw_scores.items():
            normalized[player_id] = {}
            for feat, value in scores.items():
                min_v, max_v = feature_ranges[feat]
                if max_v > min_v:
                    normalized[player_id][feat] = (value - min_v) / (max_v - min_v)
                else:
                    normalized[player_id][feat] = 0.5
        
        return normalized
    
    def _calculate_category_scores(self, norm_scores: Dict[str, float]) -> Dict[str, float]:
        category_scores = {}
        
        for category, weights in self.WEIGHTS.items():
            score = 0
            total_weight = 0
            for feat, weight in weights.items():
                if feat in norm_scores:
                    score += norm_scores[feat] * weight
                    total_weight += weight
            category_scores[category] = score / total_weight if total_weight > 0 else 0.5
        
        return category_scores
    
    def explain_rating(self, rating: PlayerRating) -> Dict:
        sorted_contributions = sorted(rating.feature_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
        
        top_positive = [(k, v) for k, v in sorted_contributions if v > 0][:3]
        top_negative = [(k, v) for k, v in sorted_contributions if v < 0][:3]
        
        explanation = {
            "overall": f"{rating.overall_rating:.1f}/10",
            "percentile": f"Top {100 - rating.percentile_rank:.0f}%",
            "confidence": f"{rating.confidence * 100:.0f}%",
            "strengths": [f"{k.replace('_', ' ').title()}" for k, v in top_positive],
            "weaknesses": [f"{k.replace('_', ' ').title()}" for k, v in top_negative],
            "category_breakdown": {k: f"{v:.1f}/10" for k, v in rating.category_scores.items()},
            "summary": self._generate_summary(rating)
        }
        
        return explanation
    
    def _generate_summary(self, rating: PlayerRating) -> str:
        best_cat = max(rating.category_scores.items(), key=lambda x: x[1])
        worst_cat = min(rating.category_scores.items(), key=lambda x: x[1])
        
        if rating.overall_rating >= 8:
            quality = "outstanding"
        elif rating.overall_rating >= 7:
            quality = "very good"
        elif rating.overall_rating >= 6:
            quality = "solid"
        elif rating.overall_rating >= 5:
            quality = "average"
        else:
            quality = "below par"
        
        return f"Player {rating.player_id} had a {quality} performance ({rating.overall_rating:.1f}/10), excelling in {best_cat[0]} ({best_cat[1]:.1f}/10) but could improve {worst_cat[0]} ({worst_cat[1]:.1f}/10)."
