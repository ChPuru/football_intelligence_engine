from typing import Dict, List, Optional, Any
from dataclasses import dataclass


@dataclass
class TacticalInsight:
    category: str
    headline: str
    detail: str
    importance: str
    team: Optional[int] = None


class InsightSummarizer:
    def __init__(self, use_llm: bool = False, llm_provider: str = "openai", model: str = "gpt-4", temperature: float = 0.7):
        self.use_llm = use_llm
        self.provider = llm_provider
        self.model = model
        self.temperature = temperature
        
    def generate(self, analysis_data: Dict[str, Any]) -> List[TacticalInsight]:
        insights = []
        
        if "possession" in analysis_data:
            insights.extend(self._possession_insights(analysis_data["possession"]))
        
        if "dominance" in analysis_data:
            insights.extend(self._dominance_insights(analysis_data["dominance"]))
        
        if "momentum" in analysis_data:
            insights.extend(self._momentum_insights(analysis_data["momentum"]))
        
        if "weaknesses" in analysis_data:
            insights.extend(self._weakness_insights(analysis_data["weaknesses"]))
        
        if "player_stats" in analysis_data:
            insights.extend(self._player_insights(analysis_data["player_stats"]))
        
        importance_order = {"high": 0, "medium": 1, "low": 2}
        insights.sort(key=lambda x: importance_order.get(x.importance, 3))
        
        return insights
    
    def _possession_insights(self, possession_data: Dict) -> List[TacticalInsight]:
        insights = []
        overall = possession_data.get("overall_possession", {})
        
        if overall:
            team_1_poss = overall.get(1, 50)
            team_2_poss = overall.get(2, 50)
            
            if abs(team_1_poss - team_2_poss) > 15:
                dominant = 1 if team_1_poss > team_2_poss else 2
                insights.append(TacticalInsight(
                    category="Possession",
                    headline=f"Team {dominant} Dominant in Possession",
                    detail=f"Team {dominant} controlled {max(team_1_poss, team_2_poss):.1f}% of possession, indicating strong territorial control.",
                    importance="high",
                    team=dominant
                ))
            
        changes = possession_data.get("possession_changes", 0)
        if changes > 50:
            insights.append(TacticalInsight(
                category="Possession",
                headline="High-Tempo Match",
                detail=f"The ball changed hands {changes} times, suggesting an open, transitional game.",
                importance="medium"
            ))
            
        return insights
    
    def _dominance_insights(self, dominance_data: Dict) -> List[TacticalInsight]:
        insights = []
        
        for team, scores in dominance_data.items():
            if not scores:
                continue
                
            avg_territorial = sum(s.territorial for s in scores) / len(scores)
            avg_pressing = sum(s.pressing for s in scores) / len(scores)
            
            if avg_pressing > 70:
                insights.append(TacticalInsight(
                    category="Pressing",
                    headline=f"Team {team} High-Press Dominance",
                    detail=f"Aggressive pressing with {avg_pressing:.1f}% intensity, limiting opponent's time on the ball.",
                    importance="high",
                    team=int(team) if isinstance(team, (int, str)) else team
                ))
        
        return insights
    
    def _momentum_insights(self, momentum_data: List) -> List[TacticalInsight]:
        insights = []
        
        if not momentum_data:
            return insights
        
        high_intensity_periods = [m for m in momentum_data if m.intensity == "high"]
        
        if high_intensity_periods:
            insights.append(TacticalInsight(
                category="Momentum",
                headline="Key Momentum Swings Detected",
                detail=f"Found {len(high_intensity_periods)} periods of high-intensity momentum, indicating pivotal match phases.",
                importance="medium"
            ))
        
        return insights
    
    def _weakness_insights(self, weaknesses: List) -> List[TacticalInsight]:
        insights = []
        
        weakness_types = {}
        for w in weaknesses:
            wtype = w.weakness_type if hasattr(w, 'weakness_type') else 'unknown'
            weakness_types[wtype] = weakness_types.get(wtype, 0) + 1
        
        if "defensive_gap" in weakness_types:
            count = weakness_types["defensive_gap"]
            insights.append(TacticalInsight(
                category="Defensive",
                headline="Defensive Gaps Exploitable",
                detail=f"Detected {count} instances of defensive gaps, presenting opportunities for through-balls.",
                importance="high"
            ))
        
        if "slow_pressure" in weakness_types:
            count = weakness_types["slow_pressure"]
            insights.append(TacticalInsight(
                category="Pressing",
                headline="Pressing Delays Observed",
                detail=f"{count} instances of slow pressure recovery, allowing time for opponent buildup.",
                importance="medium"
            ))
        
        return insights
    
    def _player_insights(self, player_stats: Dict) -> List[TacticalInsight]:
        insights = []
        
        top_distance = max(player_stats.values(), key=lambda x: x.total_distance_m, default=None)
        top_speed = max(player_stats.values(), key=lambda x: x.max_speed_kmh, default=None)
        
        if top_distance:
            insights.append(TacticalInsight(
                category="Physical",
                headline=f"Player {top_distance.player_id} Highest Work Rate",
                detail=f"Covered {top_distance.total_distance_m:.0f}m, demonstrating exceptional stamina.",
                importance="low",
                team=top_distance.team
            ))
        
        if top_speed and top_speed.max_speed_kmh > 30:
            insights.append(TacticalInsight(
                category="Physical",
                headline=f"Player {top_speed.player_id} Sprint King",
                detail=f"Reached {top_speed.max_speed_kmh:.1f} km/h, showing explosive pace.",
                importance="low",
                team=top_speed.team
            ))
        
        return insights
    
    def generate_summary(self, insights: List[TacticalInsight]) -> str:
        if not insights:
            return "No significant tactical patterns detected."
        
        high_priority = [i for i in insights if i.importance == "high"]
        
        if not high_priority:
            return "The match showed balanced play with no team establishing clear dominance."
        
        summary_parts = []
        for insight in high_priority[:3]:
            summary_parts.append(insight.detail)
        
        return " ".join(summary_parts)
