from typing import Dict, List
from string import Template


class InsightTemplates:
    POSSESSION_TEMPLATES = {
        "dominant": Template("$team dominated possession with $pct% of the ball, dictating the tempo and limiting opponent opportunities."),
        "balanced": Template("Possession was evenly contested at $team1_pct% vs $team2_pct%, reflecting a tactical battle in midfield."),
        "counter_style": Template("Despite only $pct% possession, $team remained dangerous through efficient counter-attacking play.")
    }
    
    MOMENTUM_TEMPLATES = {
        "swing": Template("A significant momentum shift occurred at $time, with $team gaining the upper hand through $reason."),
        "sustained": Template("$team maintained consistent pressure for $duration minutes, creating $chances clear chances."),
        "volatile": Template("The match saw $count momentum swings, creating an unpredictable, end-to-end contest.")
    }
    
    TACTICAL_TEMPLATES = {
        "pressing_high": Template("$team employed an aggressive high press, winning possession $count times in the attacking third."),
        "defensive_block": Template("$team set up in a compact defensive block, restricting space and limiting opponent shots to $shots."),
        "width_exploitation": Template("$team stretched the pitch effectively, creating overloads on the flanks and $crosses dangerous crosses."),
        "formation_shift": Template("$team shifted from $from_formation to $to_formation, adapting their approach to control the match.")
    }
    
    PHYSICAL_TEMPLATES = {
        "high_intensity": Template("This was a high-intensity battle with players covering an average of $avg_distance km each."),
        "sprint_heavy": Template("$team made $count sprints above 25 km/h, showing commitment to pressing and transitions."),
        "fatigue_visible": Template("Later stages showed signs of fatigue with average speeds dropping $drop% from the first half.")
    }
    
    SUMMARY_TEMPLATES = {
        "dominant_win": Template("$winner controlled proceedings from start to finish, with $loser unable to establish any sustained pressure. Key factors: $factors."),
        "close_contest": Template("A tightly contested match with little separating the sides. $team1 edged possession but $team2 created the clearer chances."),
        "comeback": Template("$team staged a remarkable comeback, overturning a deficit through improved $aspect in the second half."),
        "tactical_battle": Template("This was a chess match between coaches, with $team1's $style1 neutralizing $team2's $style2.")
    }
    
    def __init__(self, language: str = "en"):
        self.language = language
        
    def render(self, template_name: str, data: Dict, category: str = "summary") -> str:
        template_map = {
            "possession": self.POSSESSION_TEMPLATES,
            "momentum": self.MOMENTUM_TEMPLATES,
            "tactical": self.TACTICAL_TEMPLATES,
            "physical": self.PHYSICAL_TEMPLATES,
            "summary": self.SUMMARY_TEMPLATES
        }
        
        templates = template_map.get(category, {})
        template = templates.get(template_name)
        
        if template is None:
            return f"[Template not found: {category}/{template_name}]"
        
        try:
            return template.safe_substitute(data)
        except Exception as e:
            return f"[Template error: {e}]"
    
    def get_all_templates(self) -> Dict[str, List[str]]:
        return {
            "possession": list(self.POSSESSION_TEMPLATES.keys()),
            "momentum": list(self.MOMENTUM_TEMPLATES.keys()),
            "tactical": list(self.TACTICAL_TEMPLATES.keys()),
            "physical": list(self.PHYSICAL_TEMPLATES.keys()),
            "summary": list(self.SUMMARY_TEMPLATES.keys())
        }
    
    def add_custom_template(self, category: str, name: str, template_string: str):
        template_map = {
            "possession": self.POSSESSION_TEMPLATES,
            "momentum": self.MOMENTUM_TEMPLATES,
            "tactical": self.TACTICAL_TEMPLATES,
            "physical": self.PHYSICAL_TEMPLATES,
            "summary": self.SUMMARY_TEMPLATES
        }
        
        if category in template_map:
            template_map[category][name] = Template(template_string)
