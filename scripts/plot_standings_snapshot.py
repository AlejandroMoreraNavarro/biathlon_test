import os
import pandas as pd
import matplotlib.pyplot as plt

# Load standings data
df = pd.read_csv('candidate/data/standings_before_final.csv')

# Top 25 athletes sorted by points descending
df_top25 = df.sort_values(by='points', ascending=False).head(25).copy()

# Reverse order so rank 1 appears at the top of the horizontal bar chart
df_top25 = df_top25.iloc[::-1].reset_index(drop=True)

# Prepare Y-axis labels: "Rank. Name"
y_labels = [f"{int(row['rank'])}. {row['name']}" for _, row in df_top25.iterrows()]
y_pos = range(len(df_top25))

# Colors for the 4 biathlon formats
colors = {
    'pts_individual': '#2b5c8f',
    'pts_sprint': '#2ca02c',
    'pts_pursuit': '#ff7f0e',
    'pts_mass_start': '#9467bd'
}

labels_fr = {
    'pts_individual': 'Individuelle',
    'pts_sprint': 'Sprint',
    'pts_pursuit': 'Poursuite',
    'pts_mass_start': 'Mass Start'
}

fig, ax = plt.subplots(figsize=(12, 10))

lefts = [0] * len(df_top25)
for col in ['pts_individual', 'pts_sprint', 'pts_pursuit', 'pts_mass_start']:
    values = df_top25[col].values
    ax.barh(y_pos, values, left=lefts, label=labels_fr[col], color=colors[col], edgecolor='none', height=0.7)
    lefts = [l + v for l, v in zip(lefts, values)]

# Highlight Alvar Åkerman (ATH426, rank 13) with a distinct border around his total bar
for i, row in df_top25.iterrows():
    if row['athlete_id'] == 'ATH426':
        tot = row['points']
        ax.barh(i, tot, left=0, facecolor='none', edgecolor='crimson', linewidth=2.5, linestyle='-', height=0.7, label='Alvar Åkerman (13e, 936 pts)')

# Display the exact total at the end of each bar
for i, row in df_top25.iterrows():
    tot = row['points']
    is_akerman = (row['athlete_id'] == 'ATH426')
    fontweight = 'bold' if is_akerman else 'normal'
    color = 'crimson' if is_akerman else 'black'
    fontsize = 10 if is_akerman else 9
    ax.text(tot + 15, i, f'{tot:.0f}', va='center', ha='left', fontsize=fontsize, fontweight=fontweight, color=color)

# Vertical dashed reference lines
ax.axvline(x=974, color='#8c564b', linestyle='--', linewidth=1.8, alpha=0.85, label='10e rang (974 pts - Obj. Top 10)')
ax.axvline(x=745, color='#7f7f7f', linestyle='--', linewidth=1.8, alpha=0.85, label='25e rang (745 pts - Seuil Mass Start)')

ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels, fontsize=9)

# Highlight Åkerman in Y-axis labels
for label in ax.get_yticklabels():
    if 'Alvar Åkerman' in label.get_text():
        label.set_fontweight('bold')
        label.set_color('crimson')
        label.set_fontsize(10)

ax.set_xlabel('Points cumulés de Coupe du Monde', fontsize=11, fontweight='bold')
ax.set_title('Bilan cumulé des points avant la semaine finale (Top 25)\nMise en évidence d\'Alvar Åkerman (13e, 936 pts, écart -38 pts du top 10)', fontsize=13, fontweight='bold', pad=15)

ax.grid(axis='x', linestyle=':', alpha=0.6)
ax.set_axisbelow(True)

# Combined legend
handles, labels = ax.get_legend_handles_labels()
# Reorder or clean up legend if needed
ax.legend(handles, labels, loc='lower right', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)

plt.tight_layout()

# Save output
os.makedirs('outputs', exist_ok=True)
plt.savefig('outputs/bilan_points_avant_finale.png', dpi=300)
print('Graphique sauvegardé avec succès dans outputs/bilan_points_avant_finale.png')
