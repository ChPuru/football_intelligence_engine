from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import json


@dataclass
class ReportSection:
    title: str
    content: str
    data: Optional[Dict] = None
    visualizations: List[str] = field(default_factory=list)


@dataclass
class MatchReport:
    title: str
    generated_at: str
    sections: List[ReportSection]
    metadata: Dict
    
    def to_dict(self) -> Dict:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "sections": [{"title": s.title, "content": s.content, "data": s.data, "visualizations": s.visualizations} for s in self.sections],
            "metadata": self.metadata
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"*Generated: {self.generated_at}*", ""]
        for section in self.sections:
            lines.append(f"## {section.title}")
            lines.append("")
            lines.append(section.content)
            lines.append("")
            if section.data:
                lines.append("```json")
                lines.append(json.dumps(section.data, indent=2))
                lines.append("```")
                lines.append("")
        return "\n".join(lines)


class ReportBuilder:
    def __init__(self, include_visualizations: bool = True, language: str = "en", style: str = "professional"):
        self.include_viz = include_visualizations
        self.language = language
        self.style = style
        
    def build(self, analysis_data: Dict[str, Any], insights: Optional[List] = None, match_info: Optional[Dict] = None) -> MatchReport:
        sections = []
        sections.append(self._build_summary_section(analysis_data, insights))
        
        if "possession" in analysis_data:
            sections.append(self._build_possession_section(analysis_data["possession"]))
        
        if "dominance" in analysis_data or "momentum" in analysis_data:
            sections.append(self._build_tactical_section(analysis_data))
        
        if "player_stats" in analysis_data:
            sections.append(self._build_physical_section(analysis_data["player_stats"]))
        
        if "weaknesses" in analysis_data:
            sections.append(self._build_weakness_section(analysis_data["weaknesses"]))
        
        if "prediction" in analysis_data:
            sections.append(self._build_prediction_section(analysis_data["prediction"]))
        
        if match_info:
            home = match_info.get("home_team", "Team 1")
            away = match_info.get("away_team", "Team 2")
            title = f"{home} vs {away} - Tactical Analysis Report"
        else:
            title = "Match Tactical Analysis Report"
        
        return MatchReport(title=title, generated_at=datetime.now().isoformat(), sections=sections, metadata={"language": self.language, "style": self.style, "version": "1.0"})
    
    def _build_summary_section(self, data: Dict, insights: Optional[List]) -> ReportSection:
        if insights:
            high_priority = [i for i in insights if i.importance == "high"]
            summary_points = [i.headline for i in high_priority[:3]]
            content = "**Key Findings:**\n" + "\n".join(f"- {p}" for p in summary_points)
        else:
            content = "Match analysis complete. See sections below for detailed breakdown."
        return ReportSection(title="Executive Summary", content=content, visualizations=["momentum_chart"] if self.include_viz else [])
    
    def _build_possession_section(self, possession_data: Dict) -> ReportSection:
        overall = possession_data.get("overall_possession", {})
        changes = possession_data.get("possession_changes", 0)
        team_1 = overall.get(1, 50)
        team_2 = overall.get(2, 50)
        
        content = f"**Overall Possession:**\n- Team 1: {team_1:.1f}%\n- Team 2: {team_2:.1f}%\n\n**Possession Changes:** {changes}"
        return ReportSection(title="Possession Analysis", content=content, data={"team_1": team_1, "team_2": team_2, "changes": changes}, visualizations=["possession_pie", "possession_timeline"] if self.include_viz else [])
    
    def _build_tactical_section(self, data: Dict) -> ReportSection:
        content_parts = ["**Tactical Overview:**\n"]
        if "dominance" in data:
            content_parts.append("Dominance analysis reveals patterns in territorial control and pressing intensity.")
        if "momentum" in data:
            momentum = data["momentum"]
            if momentum:
                content_parts.append(f"\nMomentum analysis tracked {len(momentum)} data points, identifying key swings in match control.")
        if "formation" in data:
            content_parts.append("\nFormation recognition identified primary tactical shapes used by each team.")
        return ReportSection(title="Tactical Analysis", content="\n".join(content_parts), visualizations=["dominance_chart", "formation_viz"] if self.include_viz else [])
    
    def _build_physical_section(self, player_stats: Dict) -> ReportSection:
        if not player_stats:
            return ReportSection(title="Physical Performance", content="No player tracking data available.")
        
        team_distances = {1: [], 2: []}
        team_speeds = {1: [], 2: []}
        
        for stats in player_stats.values():
            team = stats.team
            if team in team_distances:
                team_distances[team].append(stats.total_distance_m)
                team_speeds[team].append(stats.max_speed_kmh)
        
        content = "**Team Physical Summary:**\n\n"
        for team in [1, 2]:
            if team_distances[team]:
                avg_dist = sum(team_distances[team]) / len(team_distances[team])
                max_speed = max(team_speeds[team]) if team_speeds[team] else 0
                content += f"**Team {team}:**\n- Avg Distance: {avg_dist:.0f}m per player\n- Top Speed: {max_speed:.1f} km/h\n\n"
        
        return ReportSection(title="Physical Performance", content=content, visualizations=["heatmap", "speed_chart"] if self.include_viz else [])
    
    def _build_weakness_section(self, weaknesses: List) -> ReportSection:
        if not weaknesses:
            return ReportSection(title="Vulnerabilities & Opportunities", content="No significant tactical weaknesses detected.")
        
        by_type = {}
        for w in weaknesses:
            wtype = w.weakness_type if hasattr(w, 'weakness_type') else 'other'
            if wtype not in by_type:
                by_type[wtype] = []
            by_type[wtype].append(w)
        
        content = "**Detected Vulnerabilities:**\n\n"
        for wtype, items in by_type.items():
            avg_severity = sum(i.severity for i in items) / len(items)
            content += f"- **{wtype.replace('_', ' ').title()}**: {len(items)} instances (avg severity: {avg_severity:.0f}%)\n"
        
        return ReportSection(title="Vulnerabilities & Opportunities", content=content, visualizations=["weakness_heatmap"] if self.include_viz else [])
    
    def _build_prediction_section(self, prediction: Any) -> ReportSection:
        if prediction is None:
            return ReportSection(title="Match Prediction", content="Prediction data not available.")
        
        content = f"**Predicted Outcome:**\n- Home Win: {prediction.home_win_prob * 100:.1f}%\n- Draw: {prediction.draw_prob * 100:.1f}%\n- Away Win: {prediction.away_win_prob * 100:.1f}%\n\n**Most Likely Score:** {prediction.most_likely_score[0]}-{prediction.most_likely_score[1]}\n\n**Confidence:** {prediction.confidence.upper()}"
        return ReportSection(title="Match Prediction", content=content, data={"home_win": prediction.home_win_prob, "draw": prediction.draw_prob, "away_win": prediction.away_win_prob}, visualizations=["prediction_bars"] if self.include_viz else [])
