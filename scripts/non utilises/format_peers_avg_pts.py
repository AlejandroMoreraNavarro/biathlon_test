import argparse
import os
import pandas as pd
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Analyse des pairs par points moyens réels par épreuve pour un format donné")
    parser.add_argument('--format', type=str, required=True, choices=['sprint', 'individual', 'pursuit', 'mass_start'], help="Format de course")
    args = parser.parse_args()
    fmt = args.format

    # 1. Load data
    results = pd.read_csv('candidate/data/results.csv')
    races = pd.read_csv('candidate/data/races.csv')
    shots = pd.read_csv('candidate/data/shots.csv')
    athletes = pd.read_csv('candidate/data/athletes.csv')
    morning_hr = pd.read_csv('candidate/data/morning_hr.csv')

    # Get format races and dates
    fmt_races = races[races['format'] == fmt]
    format_race_ids = fmt_races['race_id'].tolist()
    format_dates = fmt_races['date'].tolist()

    # Filter results for format races and status == 'FIN'
    res_fmt = results[results['race_id'].isin(format_race_ids)].copy()
    res_fin = res_fmt[res_fmt['status'] == 'FIN'].copy()

    # Filter shots for format races
    shots_fmt = shots[shots['race_id'].isin(format_race_ids)].copy()

    # Calculate total range time per (race_id, athlete_id)
    if not shots_fmt.empty:
        bout_times = shots_fmt.groupby(['race_id', 'athlete_id', 'bout'])['range_time_s'].first().reset_index()
        total_range = bout_times.groupby(['race_id', 'athlete_id'])['range_time_s'].sum().reset_index()
        total_range.rename(columns={'range_time_s': 'total_range_time_s'}, inplace=True)
        res_fin = res_fin.merge(total_range, on=['race_id', 'athlete_id'], how='left')
    else:
        res_fin['total_range_time_s'] = 0

    res_fin['pure_ski_time_s'] = res_fin['time_s'] - res_fin['total_range_time_s'].fillna(0)

    # Calculate stats per athlete across FIN races
    athletes_stats = []
    unique_athletes = res_fin['athlete_id'].unique()

    for aid in unique_athletes:
        ath_df = res_fin[res_fin['athlete_id'] == aid]
        nb_fin = len(ath_df)
        if nb_fin == 0:
            continue
        format_points = ath_df['points'].sum()
        avg_pts_per_fin = format_points / nb_fin
        avg_rank = ath_df['rank'].mean()
        best_rank = ath_df['rank'].min()
        worst_rank = ath_df['rank'].max()

        athletes_stats.append({
            'athlete_id': aid,
            'nb_fin': nb_fin,
            'format_points': format_points,
            'avg_pts_per_fin': avg_pts_per_fin,
            'avg_rank': avg_rank,
            'best_rank': best_rank,
            'worst_rank': worst_rank
        })

    stats_df = pd.DataFrame(athletes_stats)
    if stats_df.empty:
        print("Aucun athlète trouvé pour ce format.")
        return

    # Sort by avg_pts_per_fin descending, then format_points descending
    stats_df = stats_df.sort_values(by=['avg_pts_per_fin', 'format_points'], ascending=[False, False]).reset_index(drop=True)

    # Find Åkerman index
    ak_idx_list = stats_df.index[stats_df['athlete_id'] == 'ATH426'].tolist()
    if not ak_idx_list:
        print("Alvar Åkerman (ATH426) non trouvé dans les résultats FIN pour ce format.")
        return
    ak_idx = ak_idx_list[0]

    # Select group: max(0, idx - 10) to idx + 2
    start_idx = max(0, ak_idx - 10)
    end_idx = min(len(stats_df) - 1, ak_idx + 2)
    selected_stats = stats_df.iloc[start_idx:end_idx+1].copy()
    selected_ids = selected_stats['athlete_id'].tolist()

    # Detailed metrics for selected athletes
    selected_res_fin = res_fin[res_fin['athlete_id'].isin(selected_ids)]
    selected_shots = shots_fmt[shots_fmt['athlete_id'].isin(selected_ids)]
    selected_mhr = morning_hr[morning_hr['date'].isin(format_dates) & morning_hr['athlete_id'].isin(selected_ids)]

    detailed_list = []
    for _, row in selected_stats.iterrows():
        aid = row['athlete_id']
        ath_res = selected_res_fin[selected_res_fin['athlete_id'] == aid]
        ath_shots = selected_shots[selected_shots['athlete_id'] == aid]
        ath_mhr = selected_mhr[selected_mhr['athlete_id'] == aid]
        ath_info = athletes[athletes['athlete_id'] == aid].iloc[0]

        avg_pure_ski = ath_res['pure_ski_time_s'].mean() if not ath_res.empty else np.nan
        avg_misses = ath_res['misses_total'].mean() if not ath_res.empty else np.nan

        # Range times and accuracy from shots
        if not ath_shots.empty:
            bout_r = ath_shots.groupby(['race_id', 'bout'])['range_time_s'].first()
            avg_range_time = bout_r.mean()

            acc_overall = (ath_shots['hit'].mean()) * 100
            prone_s = ath_shots[ath_shots['position'] == 'prone']
            standing_s = ath_shots[ath_shots['position'] == 'standing']
            acc_prone = (prone_s['hit'].mean() * 100) if not prone_s.empty else np.nan
            acc_standing = (standing_s['hit'].mean() * 100) if not standing_s.empty else np.nan
        else:
            avg_range_time = np.nan
            acc_overall = np.nan
            acc_prone = np.nan
            acc_standing = np.nan

        avg_morning_hr = ath_mhr['morning_hr_bpm'].mean() if not ath_mhr.empty else np.nan
        w_kg = ath_info['mass_kg']
        cp_w = ath_info['cp_test_w']
        power_to_weight = cp_w / w_kg if w_kg > 0 else np.nan

        detailed_list.append({
            'athlete_id': aid,
            'name': ath_info['name'],
            'nb_fin': row['nb_fin'],
            'format_points': row['format_points'],
            'avg_pts_per_fin': row['avg_pts_per_fin'],
            'avg_rank': row['avg_rank'],
            'best_rank': row['best_rank'],
            'worst_rank': row['worst_rank'],
            'avg_pure_ski_time_s': avg_pure_ski,
            'avg_misses': avg_misses,
            'avg_range_time_s': avg_range_time,
            'accuracy_overall_pct': acc_overall,
            'accuracy_prone_pct': acc_prone,
            'accuracy_standing_pct': acc_standing,
            'hr_rest_bpm': ath_info['hr_rest_bpm'],
            'avg_morning_hr_bpm': avg_morning_hr,
            'hr_max_test_bpm': ath_info['hr_max_test_bpm'],
            'residence_altitude_m': ath_info['residence_altitude_m'],
            'power_to_weight_w_kg': power_to_weight
        })

    final_df = pd.DataFrame(detailed_list)
    # Compute ski_time_diff_s relative to minimum avg_pure_ski_time_s in group
    min_ski = final_df['avg_pure_ski_time_s'].min()
    final_df['ski_time_diff_s'] = final_df['avg_pure_ski_time_s'] - min_ski

    # Reorder columns logically
    cols = [
        'athlete_id', 'name', 'nb_fin', 'format_points', 'avg_pts_per_fin',
        'avg_rank', 'best_rank', 'worst_rank', 'avg_pure_ski_time_s', 'ski_time_diff_s',
        'avg_misses', 'avg_range_time_s', 'accuracy_overall_pct', 'accuracy_prone_pct',
        'accuracy_standing_pct', 'hr_rest_bpm', 'avg_morning_hr_bpm', 'hr_max_test_bpm',
        'residence_altitude_m', 'power_to_weight_w_kg'
    ]
    final_df = final_df[cols]

    # Save output CSV
    os.makedirs('outputs', exist_ok=True)
    csv_path = f'outputs/peers_{fmt}_avg_pts.csv'
    final_df.to_csv(csv_path, index=False)

    # Print full table in terminal
    print(final_df.to_string(index=False))
    print(f"\nTableau sauvegardé dans {csv_path}")

if __name__ == '__main__':
    main()
