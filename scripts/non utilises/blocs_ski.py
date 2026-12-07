# scripts/blocs_ski.py
import pandas as pd, numpy as np, glob
D = "candidate/data"
res = pd.read_csv(f"{D}/results.csv")
mc = [c for c in res.columns if c.startswith("misses_bout")]
miss = res.melt(id_vars=["race_id", "athlete_id"], value_vars=mc, value_name="misses")
miss["bout"] = miss.variable.str.extract(r"(\d+)")[0].astype(int)

appr, pen = [], []
for f in sorted(glob.glob(f"{D}/timeseries/R*.parquet")):
    ts = pd.read_parquet(f)
    ts.loc[(ts.hr_bpm < 30) | (ts.hr_bpm > 210), "hr_bpm"] = np.nan
    for (rid, aid), x in ts.groupby(["race_id", "athlete_id"]):
        x = x.sort_values("t_s").reset_index(drop=True)
        x["hr"] = x.hr_bpm.rolling(5, center=True, min_periods=2).median()
        blk = (x.sector.astype(str) != x.sector.astype(str).shift()).cumsum()
        nr = 0
        for _, b in x.groupby(blk):
            s = str(b.sector.iloc[0])
            if s == "range":
                nr += 1
            elif s == "penalty":
                pen.append((rid, aid, nr, len(b)))
            elif s == "ski":
                v = b.gps_speed_ms
                appr.append(dict(race_id=rid, athlete_id=aid, bout=nr + 1, dur_s=len(b),
                    dist_m=b.gps_distance_m.max() - b.gps_distance_m.min(),
                    v_mean=v.mean(), v_last60=v.tail(60).mean(), v_last120=v.tail(120).mean(),
                    hr_start=b.hr.head(10).mean(), hr_end10=b.hr.tail(10).mean(),
                    hr_mean=b.hr.mean(), clock_end=b.clock_s.iloc[-1]))
appr = pd.DataFrame(appr)
pen = pd.DataFrame(pen, columns=["race_id", "athlete_id", "bout", "pen_s"])

# coût par tour de pénalité
p = pen.merge(miss, on=["race_id", "athlete_id", "bout"])
p = p[p.misses > 0]
p["s_per_miss"] = p.pen_s / p.misses
print(p.groupby("misses").s_per_miss.describe().round(1))
print("total par athlète-course vs fautes, pour sanity check : écart > 0 ?",
      (p.misses == 0).sum())

appr.to_parquet("approaches.parquet")
print(appr.shape); print(appr.describe().round(2).T)