import streamlit as st
import sys
import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from utils import SampleDataGenerator, PitchVisualizer, EnhancedHeatmapGenerator
from analytics import PossessionAnalyzer, PlayerMetrics, PlayerRatingSystem, ClusterAnalyzer
from tactical import DominanceAnalyzer, MomentumTracker, WeaknessDetector, FormationAnalyzer, TacticalFingerprintAnalyzer, MomentumShiftAnalyzer
from prediction import MatchPredictor, TeamStrengthModel, PredictionExplainer
from insights import InsightSummarizer, ReportBuilder, InsightConfidenceScorer

st.set_page_config(page_title="Football Intelligence Engine", page_icon="⚽", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: bold; color: #1e88e5; text-align: center; margin-bottom: 1rem;}
    .metric-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; color: white; margin: 0.5rem 0;}
    .section-header {font-size: 1.5rem; color: #333; border-bottom: 2px solid #1e88e5; padding-bottom: 0.5rem; margin-top: 1rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">⚽ Football Intelligence & Tactical Insight Engine</p>', unsafe_allow_html=True)

with st.sidebar:
    st.header("📊 Analysis Settings")
    n_frames = st.slider("Simulation Frames", 100, 2000, 500)
    team_1_formation = st.selectbox("Team 1 Formation", ["4-4-2", "4-3-3", "3-5-2", "4-2-3-1"])
    team_2_formation = st.selectbox("Team 2 Formation", ["4-3-3", "4-4-2", "3-5-2", "5-3-2"])
    
    st.header("🎨 Visualization")
    heatmap_type = st.selectbox("Heatmap Type", ["Player", "Team", "Ball", "Comparison"])
    colormap = st.selectbox("Colormap", ["hot", "plasma", "viridis", "jet", "inferno"])
    
    if st.button("🔄 Generate Analysis", type="primary"):
        st.session_state['run_analysis'] = True

@st.cache_data
def generate_sample_data(n_frames, formation_1, formation_2):
    generator = SampleDataGenerator()
    tracks = generator.generate_tracking_data(n_frames, formation_1, formation_2)
    possession = generator.generate_possession_data(n_frames)
    player_stats = generator.generate_player_stats(22)
    return tracks, possession, player_stats

if st.session_state.get('run_analysis', False):
    
    with st.spinner("Generating tracking data..."):
        tracks, possession_data, player_stats = generate_sample_data(n_frames, team_1_formation, team_2_formation)
    
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📈 Overview", "🔥 Heatmaps", "⭐ Player Ratings", "🎯 Tactical", "📊 Momentum", "🔮 Prediction"])
    
    with tab1:
        st.markdown('<p class="section-header">Match Overview</p>', unsafe_allow_html=True)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Team 1 Possession", f"{possession_data['overall_possession'][1]:.1f}%")
        with col2:
            st.metric("Team 2 Possession", f"{possession_data['overall_possession'][2]:.1f}%")
        with col3:
            st.metric("Possession Changes", possession_data['possession_changes'])
        with col4:
            st.metric("Frames Analyzed", n_frames)
        
        viz = PitchVisualizer()
        pitch = viz.draw_pitch()
        final_positions = {pid: info["pitch_position"] for pid, info in tracks["players"][-1].items()}
        viz.draw_players(pitch, final_positions)
        if 1 in tracks["ball"][-1]:
            viz.draw_ball(pitch, tracks["ball"][-1][1]["pitch_position"])
        
        pitch_rgb = cv2.cvtColor(pitch, cv2.COLOR_BGR2RGB)
        st.image(pitch_rgb, caption="Final Frame Tactical Map", use_container_width=True)
    
    with tab2:
        st.markdown('<p class="section-header">Heatmap Analysis</p>', unsafe_allow_html=True)
        
        heatmap_gen = EnhancedHeatmapGenerator()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Team 1 Heatmap")
            heatmap_1 = heatmap_gen.generate_team_heatmap(tracks, team=1, colormap=colormap)
            pitch_1 = viz.draw_pitch()
            combined_1 = heatmap_gen.overlay_on_pitch(pitch_1, heatmap_1, alpha=0.5)
            st.image(cv2.cvtColor(combined_1, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            positions_1 = []
            for frame in tracks["players"]:
                for pid, info in frame.items():
                    if info.get("team") == 1 and info.get("pitch_position"):
                        positions_1.append(info["pitch_position"])
            
            hotspots = heatmap_gen.get_hotspots(positions_1, n_hotspots=3)
            for i, h in enumerate(hotspots):
                st.write(f"  Hotspot {i+1}: {h['zone']} ({h['intensity']*100:.0f}% intensity)")
        
        with col2:
            st.subheader("Team 2 Heatmap")
            heatmap_2 = heatmap_gen.generate_team_heatmap(tracks, team=2, colormap=colormap)
            pitch_2 = viz.draw_pitch()
            combined_2 = heatmap_gen.overlay_on_pitch(pitch_2, heatmap_2, alpha=0.5)
            st.image(cv2.cvtColor(combined_2, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            positions_2 = []
            for frame in tracks["players"]:
                for pid, info in frame.items():
                    if info.get("team") == 2 and info.get("pitch_position"):
                        positions_2.append(info["pitch_position"])
            
            hotspots = heatmap_gen.get_hotspots(positions_2, n_hotspots=3)
            for i, h in enumerate(hotspots):
                st.write(f"  Hotspot {i+1}: {h['zone']} ({h['intensity']*100:.0f}% intensity)")
        
        st.subheader("Ball Movement Heatmap")
        ball_heatmap = heatmap_gen.generate_ball_heatmap(tracks, colormap="plasma")
        pitch_ball = viz.draw_pitch()
        combined_ball = heatmap_gen.overlay_on_pitch(pitch_ball, ball_heatmap, alpha=0.5)
        st.image(cv2.cvtColor(combined_ball, cv2.COLOR_BGR2RGB), use_container_width=True)
    
    with tab3:
        st.markdown('<p class="section-header">Explainable Player Ratings</p>', unsafe_allow_html=True)
        
        rating_system = PlayerRatingSystem()
        ratings = rating_system.calculate_ratings(player_stats)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Team 1 Ratings")
            team_1_ratings = [(r.player_id, r.overall_rating, r.category_scores) for r in ratings.values() if r.team == 1]
            team_1_ratings.sort(key=lambda x: x[1], reverse=True)
            
            for pid, overall, categories in team_1_ratings[:5]:
                with st.expander(f"Player {pid}: {overall:.1f}/10"):
                    for cat, score in categories.items():
                        st.progress(int(score * 10), text=f"{cat.title()}: {score:.1f}/10")
                    
                    explanation = rating_system.explain_rating(ratings[pid])
                    st.write(explanation["summary"])
        
        with col2:
            st.subheader("Team 2 Ratings")
            team_2_ratings = [(r.player_id, r.overall_rating, r.category_scores) for r in ratings.values() if r.team == 2]
            team_2_ratings.sort(key=lambda x: x[1], reverse=True)
            
            for pid, overall, categories in team_2_ratings[:5]:
                with st.expander(f"Player {pid}: {overall:.1f}/10"):
                    for cat, score in categories.items():
                        st.progress(int(score * 10), text=f"{cat.title()}: {score:.1f}/10")
                    
                    explanation = rating_system.explain_rating(ratings[pid])
                    st.write(explanation["summary"])
    
    with tab4:
        st.markdown('<p class="section-header">Tactical Fingerprint</p>', unsafe_allow_html=True)
        
        analysis_data = {"possession": possession_data}
        
        fingerprint_analyzer = TacticalFingerprintAnalyzer()
        
        col1, col2 = st.columns(2)
        
        with col1:
            fp1 = fingerprint_analyzer.analyze("Team Alpha", analysis_data, tracks, team=1)
            st.subheader(f"Team Alpha: {fp1.style_label}")
            st.write(f"**Confidence:** {fp1.confidence*100:.1f}%")
            st.write("**Key Traits:**")
            for trait in fp1.key_traits:
                st.write(f"  • {trait}")
            
            st.write("**Style Scores:**")
            for dim, score in fp1.style_scores.items():
                st.progress(int(score * 100), text=f"{dim.replace('_', ' ').title()}: {score*100:.0f}%")
        
        with col2:
            fp2 = fingerprint_analyzer.analyze("Team Beta", analysis_data, tracks, team=2)
            st.subheader(f"Team Beta: {fp2.style_label}")
            st.write(f"**Confidence:** {fp2.confidence*100:.1f}%")
            st.write("**Key Traits:**")
            for trait in fp2.key_traits:
                st.write(f"  • {trait}")
            
            st.write("**Style Scores:**")
            for dim, score in fp2.style_scores.items():
                st.progress(int(score * 100), text=f"{dim.replace('_', ' ').title()}: {score*100:.0f}%")
        
        st.subheader("Tactical Comparison")
        comparison = fingerprint_analyzer.compare_teams("Team Alpha", "Team Beta")
        st.write(f"**Style Similarity:** {comparison['similarity']}")
        st.write(f"**Matchup Insight:** {comparison['matchup_insight']}")
        
        st.subheader("Cluster Analysis - Pressing Zones")
        cluster_analyzer = ClusterAnalyzer()
        pressing_clusters = cluster_analyzer.analyze_pressing_zones(tracks, possession_data["possession_per_frame"], team=1, n_clusters=3)
        summary = cluster_analyzer.summarize_clusters(pressing_clusters)
        st.write(f"Primary Pressing Zone: **{summary.get('primary_zone', 'N/A')}**")
        st.write(f"Zone Density: {summary.get('primary_density', 'N/A')}")
    
    with tab5:
        st.markdown('<p class="section-header">Momentum Shifts</p>', unsafe_allow_html=True)
        
        momentum_tracker = MomentumTracker(frame_rate=24, window_size=50)
        momentum_values = momentum_tracker.track(possession_data["possession_per_frame"])
        
        raw_values = [m.team_1_momentum for m in momentum_values]
        
        shift_analyzer = MomentumShiftAnalyzer(frame_rate=24, window_size=50)
        shifts = shift_analyzer.detect_shifts(raw_values)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Shifts", len(shifts))
        with col2:
            t1_gains = sum(1 for s in shifts if s.to_team == 1)
            st.metric("Team 1 Gains", t1_gains)
        with col3:
            t2_gains = sum(1 for s in shifts if s.to_team == 2)
            st.metric("Team 2 Gains", t2_gains)
        
        st.subheader("Momentum Chart")
        chart_data = pd.DataFrame({"Frame": range(len(raw_values)), "Momentum": raw_values})
        st.line_chart(chart_data, x="Frame", y="Momentum")
        
        if shifts:
            st.subheader("Detected Shifts")
            shift_df = pd.DataFrame([{"Frame": s.frame, "Time (s)": f"{s.time_seconds:.1f}", "From": f"Team {s.from_team}", "To": f"Team {s.to_team}", "Magnitude": f"{s.magnitude:.1f}", "Trigger": s.trigger} for s in shifts[:10]])
            st.dataframe(shift_df, use_container_width=True)
    
    with tab6:
        st.markdown('<p class="section-header">Match Prediction</p>', unsafe_allow_html=True)
        
        generator = SampleDataGenerator()
        teams = ["Manchester City", "Arsenal", "Liverpool", "Chelsea", "Tottenham"]
        matches_df = generator.generate_match_history(teams, 200)
        
        strength_model = TeamStrengthModel()
        strength_model.fit(matches_df)
        
        col1, col2 = st.columns(2)
        with col1:
            home_team = st.selectbox("Home Team", teams)
        with col2:
            away_options = [t for t in teams if t != home_team]
            away_team = st.selectbox("Away Team", away_options)
        
        predictor = MatchPredictor(strength_model)
        prediction = predictor.predict(home_team, away_team)
        
        if prediction:
            st.subheader("Outcome Probabilities")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Home Win", f"{prediction.home_win_prob*100:.1f}%")
            with col2:
                st.metric("Draw", f"{prediction.draw_prob*100:.1f}%")
            with col3:
                st.metric("Away Win", f"{prediction.away_win_prob*100:.1f}%")
            
            prob_data = pd.DataFrame({"Outcome": ["Home Win", "Draw", "Away Win"], "Probability": [prediction.home_win_prob, prediction.draw_prob, prediction.away_win_prob]})
            st.bar_chart(prob_data, x="Outcome", y="Probability")
            
            st.write(f"**Most Likely Score:** {prediction.most_likely_score[0]}-{prediction.most_likely_score[1]}")
            st.write(f"**Expected Goals:** {prediction.expected_home_goals:.2f} - {prediction.expected_away_goals:.2f}")
            st.write(f"**Confidence:** {prediction.confidence.upper()}")
            
            explainer = PredictionExplainer()
            explanation = explainer.explain(prediction, strength_model)
            
            st.subheader("Prediction Explanation")
            st.write(explanation["summary"])
            
            st.write("**Key Factors:**")
            for contrib in explanation["contributions"][:3]:
                direction = "+" if contrib.contribution > 0 else ""
                st.write(f"  • {contrib.feature_name}: {direction}{contrib.contribution:.2f} - {contrib.description}")
            
            confidence_scorer = InsightConfidenceScorer()
            conf_score = confidence_scorer.score_prediction_insight(prediction, strength_model)
            st.info(f"**Confidence Level:** {conf_score.level} ({conf_score.value*100:.0f}%) - {conf_score.interpretation}")

else:
    st.info("👈 Click 'Generate Analysis' in the sidebar to start analyzing!")
    
    st.markdown("""
    ### Features
    - 📈 **Overview**: Possession stats and tactical map
    - 🔥 **Heatmaps**: Player, team, and ball heatmaps with hotspot detection
    - ⭐ **Player Ratings**: Explainable ratings with category breakdown
    - 🎯 **Tactical**: Style fingerprinting and cluster analysis
    - 📊 **Momentum**: Shift detection and visualization
    - 🔮 **Prediction**: Match outcome prediction with explanations
    """)
