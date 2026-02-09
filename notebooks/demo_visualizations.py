import sys
sys.path.append('../src')

from utils import SampleDataGenerator, PitchVisualizer
import numpy as np
import cv2
import os

print("=" * 60)
print("FOOTBALL INTELLIGENCE ENGINE - VISUALIZATION DEMO")
print("=" * 60)

generator = SampleDataGenerator()
viz = PitchVisualizer(pitch_length=105.0, pitch_width=68.0, scale=10.0)

OUTPUT_DIR = "../outputs/visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n--- BASIC PITCH VISUALIZATION ---")
pitch = viz.draw_pitch()
print(f"Pitch dimensions: {viz.image_width}x{viz.image_height} pixels")
cv2.imwrite(os.path.join(OUTPUT_DIR, "01_empty_pitch.png"), pitch)
print(f"Saved: {OUTPUT_DIR}/01_empty_pitch.png")

print("\n--- TACTICAL MAP WITH PLAYERS ---")
tracks = generator.generate_tracking_data(n_frames=100, formation_1="4-4-2", formation_2="4-3-3")
tactical_map = viz.draw_pitch()
final_positions = {pid: info["pitch_position"] for pid, info in tracks["players"][-1].items()}
team_colors = {pid: (66, 66, 255) if info["team"] == 1 else (255, 66, 66) for pid, info in tracks["players"][-1].items()}
viz.draw_players(tactical_map, final_positions, team_colors)
ball_pos = tracks["ball"][-1][1]["pitch_position"]
viz.draw_ball(tactical_map, ball_pos)
cv2.imwrite(os.path.join(OUTPUT_DIR, "02_tactical_map.png"), tactical_map)
print(f"Saved: {OUTPUT_DIR}/02_tactical_map.png")

print("\n--- BALL MOVEMENT TRAIL ---")
trail_map = viz.draw_pitch()
ball_trail = [tracks["ball"][i][1]["pitch_position"] for i in range(len(tracks["ball"]))]
viz.draw_trail(trail_map, ball_trail, color=(0, 200, 200))
viz.draw_ball(trail_map, ball_trail[-1])
cv2.imwrite(os.path.join(OUTPUT_DIR, "03_ball_trail.png"), trail_map)
print(f"Saved: {OUTPUT_DIR}/03_ball_trail.png")

print("\n--- HEATMAP GENERATION ---")
def create_heatmap(positions, pitch_size=(105, 68), resolution=50):
    heatmap = np.zeros((resolution, int(resolution * pitch_size[0] / pitch_size[1])))
    for x, y in positions:
        col = int(x / pitch_size[0] * (heatmap.shape[1] - 1))
        row = int(y / pitch_size[1] * (heatmap.shape[0] - 1))
        col = min(max(col, 0), heatmap.shape[1] - 1)
        row = min(max(row, 0), heatmap.shape[0] - 1)
        heatmap[row, col] += 1
    heatmap = cv2.GaussianBlur(heatmap, (15, 15), 0)
    heatmap = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    return heatmap

player_1_positions = []
for frame in tracks["players"]:
    if 1 in frame:
        player_1_positions.append(frame[1]["pitch_position"])

heatmap = create_heatmap(player_1_positions)
heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
heatmap_resized = cv2.resize(heatmap_color, (viz.image_width, viz.image_height))
pitch_overlay = viz.draw_pitch()
alpha = 0.6
heatmap_viz = cv2.addWeighted(pitch_overlay, 1-alpha, heatmap_resized, alpha, 0)
cv2.imwrite(os.path.join(OUTPUT_DIR, "04_player_heatmap.png"), heatmap_viz)
print(f"Saved: {OUTPUT_DIR}/04_player_heatmap.png")

print("\n--- TEAM FORMATION SHAPES ---")
from scipy.spatial import ConvexHull
formation_viz = viz.draw_pitch()
viz.draw_players(formation_viz, final_positions, team_colors)

for team in [1, 2]:
    team_positions = [(info["pitch_position"]) for info in tracks["players"][-1].values() if info["team"] == team]
    if len(team_positions) >= 3:
        points = np.array(team_positions)
        try:
            hull = ConvexHull(points)
            hull_points = []
            for vertex in hull.vertices:
                px, py = viz._to_pixel(points[vertex][0], points[vertex][1])
                hull_points.append([px, py])
            hull_points = np.array(hull_points, dtype=np.int32)
            color = (66, 66, 200) if team == 1 else (200, 66, 66)
            cv2.polylines(formation_viz, [hull_points], True, color, 2)
        except:
            pass

cv2.imwrite(os.path.join(OUTPUT_DIR, "05_team_shapes.png"), formation_viz)
print(f"Saved: {OUTPUT_DIR}/05_team_shapes.png")

print("\n--- ZONE OCCUPATION GRID ---")
zone_viz = viz.draw_pitch()
zone_cols, zone_rows = 3, 3
zone_width = viz.pitch_length / zone_cols
zone_height = viz.pitch_width / zone_rows
zone_counts = {1: np.zeros((zone_rows, zone_cols)), 2: np.zeros((zone_rows, zone_cols))}

for info in tracks["players"][-1].values():
    pos = info["pitch_position"]
    team = info["team"]
    col = min(int(pos[0] / zone_width), zone_cols - 1)
    row = min(int(pos[1] / zone_height), zone_rows - 1)
    zone_counts[team][row, col] += 1

for row in range(zone_rows):
    for col in range(zone_cols):
        x1 = col * zone_width
        y1 = row * zone_height
        x2 = x1 + zone_width
        y2 = y1 + zone_height
        p1 = viz._to_pixel(x1, y1)
        p2 = viz._to_pixel(x2, y2)
        cv2.rectangle(zone_viz, p1, p2, (200, 200, 200), 1)
        center = viz._to_pixel(x1 + zone_width/2, y1 + zone_height/2)
        text = f"T1:{int(zone_counts[1][row,col])} T2:{int(zone_counts[2][row,col])}"
        cv2.putText(zone_viz, text, (center[0]-40, center[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

cv2.imwrite(os.path.join(OUTPUT_DIR, "06_zone_occupation.png"), zone_viz)
print(f"Saved: {OUTPUT_DIR}/06_zone_occupation.png")

print("\n--- MOMENTUM CHART (ASCII) ---")
possession_data = generator.generate_possession_data(100)
possession = possession_data["possession_per_frame"]
window = 10
momentum = []
for i in range(len(possession)):
    start = max(0, i - window)
    window_poss = possession[start:i+1]
    team_1_pct = sum(1 for p in window_poss if p == 1) / len(window_poss)
    momentum.append((team_1_pct - 0.5) * 100)

print("\nMomentum Over Time (Team 1 > 0, Team 2 < 0):")
chart_width = 50
for i in range(0, len(momentum), 10):
    val = momentum[i]
    bar_pos = int((val + 50) / 100 * chart_width)
    bar = ['-'] * chart_width
    bar[chart_width // 2] = '|'
    bar[bar_pos] = '*'
    print(f"  Frame {i:3d}: {''.join(bar)} {val:+.1f}")

print("\n--- SUMMARY ---")
print(f"\nGenerated {6} visualization images:")
print(f"  1. Empty pitch")
print(f"  2. Tactical map with players")
print(f"  3. Ball movement trail")
print(f"  4. Player heatmap overlay")
print(f"  5. Team formation shapes")
print(f"  6. Zone occupation grid")
print(f"\nOutput directory: {OUTPUT_DIR}")

print("\n" + "=" * 60)
print("VISUALIZATION DEMO COMPLETE")
print("=" * 60)
