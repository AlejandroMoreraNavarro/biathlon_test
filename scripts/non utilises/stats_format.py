import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(description="Stats par format basées sur le classement de la discipline")
    parser.add_argument('--format', type=str, required=True, choices=['sprint', 'individual', 'pursuit', 'mass_start'], help="Format de course")
    args = parser.parse_args()
    
    fmt = args.format
    
    # 1. Load data
    results = pd.read_csv('candidate/data/results.csv')
    races = pd.read_csv('candidate/data/races.csv')
    shots = pd.read_csv('candidate/data/shots.csv')
    athletes = pd.read_csv('candidate/data/athletes.csv')
    standings = pd.read_csv('candidate/data/standings_before_final.csv')
    morning_hr = pd.read_csv('candidate/data/morning_hr.csv')
    
    # Sort standings by discipline points descending to get discipline rank
    fmt_pts_col = f"pts_{fmt}" if f"pts_{fmt}" in standings.columns else 'points'
    standings_sorted = standings.sort_values(by=fmt_pts_col, ascending=False).reset_index(drop=True)
    
    # Find Åkerman index in this discipline ranking
    ak_idx_list = standings_sorted.index[standings_sorted['athlete_id'] == 'ATH426'].tolist()
    if not ak_idx_list:
        print("ATH426 not found in standings")
        return
    ak_idx = ak_idx_list[0]
    
    # 10 ahead, Åkerman, 2 behind in this discipline
    start_idx = max(0, ak_idx - 10)
    end_idx = min(len(standings_sorted) - 1, ak_idx + 2)
    
    target_standings = standings_sorted.iloc[start_idx:end_idx+1].copy()
    target_ids = target_standings['athlete_id'].tolist()
    
    format_races = races[races['format'] == fmt]['race_id'].tolist()
    res_fmt = results[results['race_id'].isin(format_races) & results['athlete_id'].isin(target_ids)].copy()
    shots_fmt = shots[shots['race_id'].isin(format_races) & shots['athlete_id'].isin(target_ids)].copy()
    
    if not shots_fmt.empty:
        bout_range_times = shots_fmt.groupby(['race_id', 'athlete_id', 'bout'])['range_time_s'].first().reset_index()
        total_range_time = bout_range_times.groupby(['race_id', 'athlete_id'])['range_time_s'].sum().reset_index()
        total_range_time.rename(columns={'range_time_s': 'total_range_time_s'}, inplace=True)
        res_fmt = res_fmt.merge(total_range_time, on=['race_id', 'athlete_id'], how='left')
    else:
        res_fmt['total_range_time_s'] = 0
        
    res_fmt['pure_ski_time_s'] = res_fmt['time_s'] - res_fmt['total_range_time_s'].fillna(0)
    
    if not shots_fmt.empty and 'hit' in shots_fmt.columns:
        acc_overall = shots_fmt.groupby('athlete_id')['hit'].mean() * 100
        prone_shots = shots_fmt[shots_fmt['position'].isin(['prone', 'couche', 'C'])]
        standing_shots = shots_fmt[shots_fmt['position'].isin(['standing', 'debout', 'D'])]
        acc_prone = prone_shots.groupby('athlete_id')['hit'].mean() * 100 if not prone_shots.empty else pd.Series(dtype=float)
        acc_standing = standing_shots.groupby('athlete_id')['hit'].mean() * 100 if not standing_shots.empty else pd.Series(dtype=float)
        avg_range_time = shots_fmt.groupby(['race_id', 'athlete_id', 'bout'])['range_time_s'].first().groupby('athlete_id').mean()
    else:
        acc_overall = pd.Series(dtype=float)
        acc_prone = pd.Series(dtype=float)
        acc_standing = pd.Series(dtype=float)
        avg_range_time = pd.Series(dtype=float)
        
    format_dates = races[races['format'] == fmt]['date'].tolist()
    mhr_fmt = morning_hr[morning_hr['date'].isin(format_dates) & morning_hr['athlete_id'].isin(target_ids)]
    avg_mhr = mhr_fmt.groupby('athlete_id')['morning_hr_bpm'].mean() if not mhr_fmt.empty else pd.Series(dtype=float)
    
    fin_res = res_fmt[res_fmt['status'] == 'FIN']
    
    summary_list = []
    for rank_disc, (_, s_row) in enumerate(target_standings.iterrows(), start=start_idx+1):
        aid = s_row['athlete_id']
        ath_row = athletes[athletes['athlete_id'] == aid].iloc[0]
        
        ath_res = fin_res[fin_res['athlete_id'] == aid]
        nb_fin = len(ath_res)
        
        total_pts = s_row[fmt_pts_col]
        
        avg_rank = ath_res['rank'].mean() if nb_fin > 0 else np.nan
        best_rank = ath_res['rank'].min() if nb_fin > 0 else np.nan
        worst_rank = ath_res['rank'].max() if nb_fin > 0 else np.nan
        avg_ski_time = ath_res['pure_ski_time_s'].mean() if nb_fin > 0 else np.nan
        avg_misses = ath_res['misses_total'].mean() if nb_fin > 0 else np.nan
        
        p_acc = acc_prone.get(aid, np.nan)
        s_acc = acc_standing.get(aid, np.nan)
        tot_acc = acc_overall.get(aid, np.nan)
        avg_r_time = avg_range_time.get(aid, np.nan)
        
        w_kg = ath_row['mass_kg']
        cp_w = ath_row['cp_test_w']
        w_per_kg = cp_w / w_kg if w_kg > 0 else np.nan
        
        summary_list.append({
            'athlete_id': aid,
            'name': s_row['name'],
            'discipline_rank': rank_disc,
            'general_rank': s_row['rank'],
            'nb_fin': nb_fin,
            'format_points': total_pts,
            'avg_points_per_race': total_pts / 9.0,
            'avg_rank': avg_rank,
            'best_rank': best_rank,
            'worst_rank': worst_rank,
            'avg_pure_ski_time_s': avg_ski_time,
            'avg_misses': avg_misses,
            'accuracy_overall_pct': tot_acc,
            'accuracy_prone_pct': p_acc,
            'accuracy_standing_pct': s_acc,
            'avg_range_time_s': avg_r_time,
            'residence_altitude_m': ath_row['residence_altitude_m'],
            'power_to_weight_w_kg': w_per_kg,
            'hr_rest_bpm': ath_row['hr_rest_bpm'],
            'hr_max_test_bpm': ath_row['hr_max_test_bpm'],
            'avg_morning_hr_bpm': avg_mhr.get(aid, np.nan)
        })
        
    summary_df = pd.DataFrame(summary_list)
    best_ski_time = summary_df['avg_pure_ski_time_s'].min()
    summary_df['ski_time_diff_s'] = summary_df['avg_pure_ski_time_s'] - best_ski_time
    
    os.makedirs('outputs', exist_ok=True)
    csv_path = f'outputs/stats_{fmt}_disc_top10_ahead.csv'
    summary_df.to_csv(csv_path, index=False)
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 10))
    names = summary_df['name'].tolist()
    y_pos = range(len(summary_df))
    colors = ['crimson' if aid == 'ATH426' else '#2b5c8f' for aid in summary_df['athlete_id']]
    
    ax1.barh(y_pos, summary_df['ski_time_diff_s'], color=colors, height=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"D{int(r)} (G{int(g)}) - {n}" for r, g, n in zip(summary_df['discipline_rank'], summary_df['general_rank'], names)], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel('Écart moyen de temps de ski pur (s vs meilleur)', fontsize=10, fontweight='bold')
    ax1.set_title(f"Performance Ski ({fmt} — Classement Discipline)", fontsize=11, fontweight='bold')
    ax1.grid(axis='x', linestyle=':', alpha=0.6)
    
    ax2.barh(y_pos, summary_df['accuracy_overall_pct'], color=colors, height=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"D{int(r)} (G{int(g)}) - {n}" for r, g, n in zip(summary_df['discipline_rank'], summary_df['general_rank'], names)], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel('Précision globale au tir (%)', fontsize=10, fontweight='bold')
    ax2.set_title(f"Performance Tir ({fmt} — Classement Discipline)", fontsize=11, fontweight='bold')
    ax2.grid(axis='x', linestyle=':', alpha=0.6)
    ax2.set_xlim(50, 100)
    
    plt.suptitle(f"Analyse comparative par discipline (10 athlètes devant Åkerman) — Format : {fmt.upper()}\n(Alvar Åkerman ATH426 en rouge)", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    png_path = f'outputs/profil_{fmt}_disc_top10_ahead.png'
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    ak = summary_df[summary_df['athlete_id'] == 'ATH426'].iloc[0]
    print(f"Format: {fmt.upper()} | Åkerman (Rang Disc {ak['discipline_rank']}, Gén {ak['general_rank']}): {ak['format_points']} pts ({ak['avg_points_per_race']:.1f} pts/c).")
    print(f"Ski: {ak['avg_pure_ski_time_s']:.1f}s (+{ak['ski_time_diff_s']:.1f}s vs meilleur) | Tir: {ak['accuracy_overall_pct']:.1f}% ({ak['avg_misses']:.1f} fautes/c).")
    print(f"Fichiers générés : {csv_path} | {png_path}")

if __name__ == '__main__':
    main()
