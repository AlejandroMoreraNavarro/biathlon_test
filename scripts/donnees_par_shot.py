# scripts/donnees_par_shot.py
import pandas as pd, numpy as np

D = "candidate/data"
shots = pd.read_csv(f"{D}/shots.csv")
races = pd.read_csv(f"{D}/races.csv")
ath   = pd.read_csv(f"{D}/athletes.csv")

# --- variables au niveau du passage au tir (bout) ---
k = ["race_id", "athlete_id", "bout"]
shots = shots.sort_values(k + ["shot"])
g = shots.groupby(k)
shots["setup_s"] = g.shot_time_race_s.transform("min") - shots.range_arrival_race_s  # arrivée -> 1re balle
shots["pace_s"]  = g.shot_time_race_s.transform(lambda x: x.diff().mean())           # cadence entre balles
shots["prev_hit"] = g.hit.shift(1)                                                   # NaN pour la 1re balle

# --- FC : fenêtre avant l'arrivée au pas de tir + FC au moment du tir ---
hr_rows = []
for rid, sh in shots.groupby("race_id"):
    ts = pd.read_parquet(f"{D}/timeseries/{rid}.parquet",
                         columns=["athlete_id", "t_s", "hr_bpm"])
    ts.loc[(ts.hr_bpm < 30) | (ts.hr_bpm > 220), "hr_bpm"] = np.nan
    hr = {a: x.set_index("t_s").hr_bpm for a, x in ts.groupby("athlete_id")}
    for r in sh.itertuples():
        h = hr.get(r.athlete_id)
        if h is None:
            hr_rows.append((r.Index, np.nan, np.nan)); continue
        arr = r.range_arrival_race_s
        pre = h[(h.index >= arr - 10) & (h.index < arr)].mean()   # FC moyenne des 10 s avant l'arrivée
        at  = h[(h.index >= r.shot_time_race_s - 2) & (h.index <= r.shot_time_race_s)].mean()
        hr_rows.append((r.Index, pre, at))
hrdf = pd.DataFrame(hr_rows, columns=["idx", "hr_pre10", "hr_shot"]).set_index("idx")
shots = shots.join(hrdf)

# --- contexte course et athlète ---
df = (shots
      .merge(races[["race_id", "format", "stage", "date", "station_air_temp_c",
                    "station_wind_ms", "station_glide_index", "snow_condition"]], on="race_id")
      .merge(ath[["athlete_id", "mass_kg", "hr_max_test_bpm", "residence_altitude_m"]], on="athlete_id"))
df["hr_pre_pct"] = df.hr_pre10 / df.hr_max_test_bpm   # effort relatif, comparable entre athlètes

df.to_parquet("shots_features.parquet")
print(df.shape)
print(df.isna().sum()[lambda s: s > 0])
print(df[["hit", "setup_s", "pace_s", "hr_pre10", "hr_shot", "hr_pre_pct"]].describe().round(2))
print(df.groupby("position").hit.mean().round(3))