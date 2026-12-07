import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# 1. Load data
results = pd.read_csv('candidate/data/results.csv')
races = pd.read_csv('candidate/data/races.csv')
athletes = pd.read_csv('candidate/data/athletes.csv')
standings = pd.read_csv('candidate/data/standings_before_final.csv')

# Sort races chronologiquement par race_id (R01 à R36)
races = races.sort_values('race_id').reset_index(drop=True)
race_ids = races['race_id'].tolist()

# Map race_id to format
race_format = dict(zip(races['race_id'], races['format']))

# Build full grid of athlete_id x race_id
athlete_ids = standings.sort_values('rank')['athlete_id'].tolist()

# Let's map each (athlete_id, race_id) status
status_map = {}
for _, row in results.iterrows():
    status_map[(row['athlete_id'], row['race_id'])] = row['status'] # 'FIN' or 'DNF'

# Determine qualification / participation status for each athlete & race
# Formats: individual, sprint, pursuit, mass_start
# Pursuit (R03, R07, R11, R15, R19, R23, R27, R31, R35): top 60 from preceding sprint (R02, R06, etc.)
# Mass Start (R04, R08, R12, R16, R20, R24, R28, R32, R36): top 30 in result rows for that race.

participation_data = []

for aid in athlete_ids:
    row_standings = standings[standings['athlete_id'] == aid].iloc[0]
    name = row_standings['name']
    rank = row_standings['rank']
    total_points = row_standings['points']
    
    fin_count = 0
    dnf_count = 0
    dns_count = 0
    abs_ind_sprint = 0
    abs_qual = 0
    
    race_statuses = {}
    
    for rid in race_ids:
        fmt = race_format[rid]
        st = status_map.get((aid, rid), None)
        
        if st == 'FIN':
            race_statuses[rid] = 'FIN'
            fin_count += 1
        elif st == 'DNF':
            race_statuses[rid] = 'DNF'
            dnf_count += 1
        else:
            # Not in results. Let's check why:
            if fmt in ['individual', 'sprint']:
                # absence (impasse / blessure / DNS)
                race_statuses[rid] = 'ABS'
                abs_ind_sprint += 1
            elif fmt == 'pursuit':
                # Check if qualified (was in preceding sprint result)
                # Find preceding sprint index
                r_num = int(rid[1:])
                prev_sprint = f"R{r_num-1:02d}"
                prev_st = status_map.get((aid, prev_sprint), None)
                if prev_st in ['FIN', 'DNF']:
                    # Did they make top 60? In our dataset, all 60 usually run sprint, but let's check if they finished sprint.
                    race_statuses[rid] = 'NQ'
                    abs_qual += 1
                else:
                    race_statuses[rid] = 'ABS'
                    abs_ind_sprint += 1
            elif fmt == 'mass_start':
                # Mass start has 30 starters. If not in results for mass start, was not qualified.
                race_statuses[rid] = 'NQ'
                abs_qual += 1
                
    participation_data.append({
        'athlete_id': aid,
        'name': name,
        'rank': rank,
        'points': total_points,
        'nb_FIN': fin_count,
        'nb_DNF': dnf_count,
        'nb_DNS': dns_count,
        'abs_ind_sprint': abs_ind_sprint,
        'abs_qual': abs_qual,
        'total_absences': 36 - fin_count,
        'avg_pts_per_fin': total_points / fin_count if fin_count > 0 else 0,
        'statuses': race_statuses
    })

part_df = pd.DataFrame(participation_data)

# 2. Print analysis in terminal
print("=== ANALYSE DE PARTICIPATION (Top 25 et rivaux autour d'Alvar Åkerman ATH426) ===")
print(part_df[['rank', 'name', 'athlete_id', 'nb_FIN', 'nb_DNF', 'abs_ind_sprint', 'abs_qual', 'total_absences', 'points', 'avg_pts_per_fin']].head(25).to_string(index=False))

print("\n=== FOCUS RANGS 8 à 16 (Rivaux directs d'Alvar Åkerman ATH426) ===")
focus_df = part_df[(part_df['rank'] >= 8) & (part_df['rank'] <= 16)]
print(focus_df[['rank', 'name', 'athlete_id', 'nb_FIN', 'points', 'avg_pts_per_fin']].to_string(index=False))

# 3. Visualization: Heatmap for top 25 athletes across 36 races
top25_df = part_df.sort_values('rank').head(25).reset_index(drop=True)

# Map status to numeric codes for heatmap
# FIN: 3, DNF: 2, NQ (non qualifié): 1, ABS (absent): 0
code_map = {'FIN': 3, 'DNF': 2, 'NQ': 1, 'ABS': 0}

matrix = np.zeros((25, 36))
for i, row in top25_df.iterrows():
    for j, rid in enumerate(race_ids):
        st = row['statuses'][rid]
        matrix[i, j] = code_map.get(st, 0)

fig, ax = plt.subplots(figsize=(16, 10))

# Custom colormap: 0=ABS (light grey), 1=NQ (lighter blue/grey), 2=DNF (orange), 3=FIN (steel blue/green)
cmap = mcolors.ListedColormap(['#e0e0e0', '#b0c4de', '#ff7f0e', '#2ca02c'])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm = mcolors.BoundaryNorm(bounds, cmap.N)

im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect='auto')

# Axes ticks and labels
ax.set_xticks(range(36))
ax.set_xticklabels(race_ids, rotation=90, fontsize=8)

y_labels = [f"{int(row['rank'])}. {row['name']}" for _, row in top25_df.iterrows()]
ax.set_yticks(range(25))
ax.set_yticklabels(y_labels, fontsize=9)

# Highlight Åkerman in Y-axis labels
for label in ax.get_yticklabels():
    if 'Alvar Åkerman' in label.get_text():
        label.set_fontweight('bold')
        label.set_color('crimson')
        label.set_fontsize(10)

# Grid lines
ax.set_xticks(np.arange(-.5, 36, 1), minor=True)
ax.set_yticks(np.arange(-.5, 25, 1), minor=True)
ax.grid(which="minor", color="white", linestyle='-', linewidth=1)

# Colorbar legend
cbar = fig.colorbar(im, ticks=[0, 1, 2, 3], orientation='horizontal', pad=0.08, shrink=0.6)
cbar.ax.set_xticklabels(['Absent (Impasse/Blessuré)', 'Non qualifié (Poursuite/Mass)', 'DNF (Abandon)', 'FIN (Terminé)'])

ax.set_title("Heatmap de participation des 25 premiers athlètes sur 36 courses\nAlvar Åkerman (13e) mis en évidence", fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Courses (R01 - R36)", fontsize=11, fontweight='bold')
ax.set_ylabel("Athlètes (Rang au classement général)", fontsize=11, fontweight='bold')

plt.tight_layout()
os.makedirs('outputs', exist_ok=True)
plt.savefig('outputs/participation_top25.png', dpi=300)
print("\nHeatmap sauvegardée dans outputs/participation_top25.png")
