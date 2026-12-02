import os
import pandas as pd
import matplotlib.pyplot as plt

# Load standings data
df = pd.read_csv('candidate/data/standings_before_final.csv')

# Consider top 25 overall athletes (or top 25 per discipline)
# Let's take top 25 overall athletes as a base, or top 25 per discipline.
# Taking top 25 overall ensures consistency with the previous snapshot chart.
df_top25 = df.sort_values(by='points', ascending=False).head(25).copy()

disciplines = {
    'pts_individual': {'title': 'Individuelle (20 km)', 'color': '#2b5c8f', 'filename': 'outputs/points_moyens_individual.png'},
    'pts_sprint': {'title': 'Sprint (10 km)', 'color': '#2ca02c', 'filename': 'outputs/points_moyens_sprint.png'},
    'pts_pursuit': {'title': 'Poursuite (12.5 km)', 'color': '#ff7f0e', 'filename': 'outputs/points_moyens_pursuit.png'},
    'pts_mass_start': {'title': 'Mass Start (15 km)', 'color': '#9467bd', 'filename': 'outputs/points_moyens_mass_start.png'}
}

os.makedirs('outputs', exist_ok=True)

for col, info in disciplines.items():
    # Calculate average points per race (9 races per format)
    df_top25['avg_pts'] = df_top25[col] / 9.0
    
    # Sort by average points descending for this discipline
    df_sorted = df_top25.sort_values(by='avg_pts', ascending=True).reset_index(drop=True)
    
    y_labels = [f"{int(row['rank'])}. {row['name']}" for _, row in df_sorted.iterrows()]
    y_pos = range(len(df_sorted))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    bars = []
    for i, row in df_sorted.iterrows():
        is_akerman = (row['athlete_id'] == 'ATH426')
        color = 'crimson' if is_akerman else info['color']
        edgecolor = 'black' if is_akerman else 'none'
        linewidth = 1.5 if is_akerman else 0
        
        b = ax.barh(i, row['avg_pts'], color=color, edgecolor=edgecolor, linewidth=linewidth, height=0.7)
        bars.append(b)
        
        # Display exact average value at the end of the bar
        fontweight = 'bold' if is_akerman else 'normal'
        text_color = 'crimson' if is_akerman else 'black'
        ax.text(row['avg_pts'] + 0.5, i, f"{row['avg_pts']:.1f}", va='center', ha='left', fontsize=9, fontweight=fontweight, color=text_color)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9)
    
    # Highlight Åkerman in Y-axis labels
    for label in ax.get_yticklabels():
        if 'Alvar Åkerman' in label.get_text():
            label.set_fontweight('bold')
            label.set_color('crimson')
            label.set_fontsize(10)
            
    ax.set_xlabel('Points moyens par épreuve (pts / 9 courses)', fontsize=11, fontweight='bold')
    ax.set_title(f"Moyenne des points par course — {info['title']}\nTop 25 athlètes (Alvar Åkerman en évidence)", fontsize=13, fontweight='bold', pad=15)
    
    ax.grid(axis='x', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    plt.savefig(info['filename'], dpi=300)
    plt.close()
    print(f"Graphique sauvegardé : {info['filename']}")
