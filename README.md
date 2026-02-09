# Football Intelligence & Tactical Insight Engine

A unified football analytics platform integrating computer vision, tactical analysis, match prediction, AI-driven insights, and an interactive dashboard.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run interactive dashboard
streamlit run dashboard/app.py

# Or run demos with sample data
python notebooks/demo_advanced_features.py
```

## Features

### Core Analytics
| Layer | Capabilities |
|-------|-------------|
| **Vision** | YOLO detection, ByteTrack tracking, team classification, pitch projection |
| **Analytics** | Possession, player metrics, spatial analysis, event detection |
| **Tactical** | Dominance, momentum, weakness detection, formation recognition |
| **Prediction** | Poisson-based outcomes, team strength modeling, explainability |
| **Insights** | NL summaries, templates, reports, confidence scoring |

### Advanced Features (New!)
| Feature | Description |
|---------|-------------|
| 📊 **Interactive Dashboard** | Streamlit app with all analytics visualized |
| 🔥 **Enhanced Heatmaps** | Player, team, ball, comparison, contours with hotspot detection |
| 🎯 **Cluster Analysis** | Pressing zones, passing clusters, defensive blocks |
| ⭐ **Player Ratings** | Explainable 1-10 scores with category breakdown |
| 🎭 **Tactical Fingerprint** | Team style identification and comparison |
| 📈 **Momentum Shifts** | Detection, classification, and visualization |
| ✅ **Confidence Scoring** | Statistical backing for all insights |

## Project Structure

```
football_intelligence_engine/
├── dashboard/
│   └── app.py               # Streamlit interactive dashboard
├── notebooks/               # 6 demo scripts
├── src/
│   ├── vision/              # 4 files - CV pipeline
│   ├── analytics/           # 6 files - Core analytics + ratings/clusters
│   ├── tactical/            # 6 files - Tactical + fingerprint/shifts
│   ├── prediction/          # 3 files - Match prediction
│   ├── insights/            # 4 files - NL generation + confidence
│   └── utils/               # 7 files - Utilities + heatmaps
├── config/                  # YAML configuration
├── data/sample/             # Sample test data
└── requirements.txt
```

## Demo Notebooks

| Notebook | Focus |
|----------|-------|
| `demo_full_pipeline.py` | End-to-end analysis |
| `demo_tracking_analysis.py` | Player tracking, metrics |
| `demo_tactical_analysis.py` | Dominance, formations |
| `demo_match_prediction.py` | Predictions with explanations |
| `demo_visualizations.py` | Heatmaps, charts |
| `demo_advanced_features.py` | All new Phase 5 features |

All demos run with **synthetic data** - no video files needed!

## Usage Examples

### Run Dashboard
```bash
streamlit run dashboard/app.py
```

### Player Ratings
```python
from src.analytics import PlayerRatingSystem

rating_system = PlayerRatingSystem()
ratings = rating_system.calculate_ratings(player_stats)
explanation = rating_system.explain_rating(ratings[1])
print(explanation["summary"])
```

### Tactical Fingerprint
```python
from src.tactical import TacticalFingerprintAnalyzer

analyzer = TacticalFingerprintAnalyzer()
fp = analyzer.analyze("Team A", analysis_data, tracks, team=1)
print(f"Style: {fp.style_label}, Traits: {fp.key_traits}")
```

### Confidence Scoring
```python
from src.insights import InsightConfidenceScorer

scorer = InsightConfidenceScorer()
score = scorer.score_possession_insight(possession_data, n_frames)
print(f"Confidence: {score.level} - {score.interpretation}")
```

## Requirements

- Python 3.8+
- streamlit, opencv-python, numpy, pandas, scipy
- scikit-learn, ultralytics, plotly, seaborn

## License

MIT License
