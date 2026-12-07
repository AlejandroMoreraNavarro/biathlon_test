# scripts/ski_par_format.py
import pandas as pd, numpy as np, statsmodels.formula.api as smf
D = "candidate/data"

# ---------- A) modèle de ski par format ----------
ap = pd.read_parquet("approaches.parquet")
shots0 = pd.read_csv(f"{D}/shots.csv", usecols=["race_id","athlete_id","bout"]).drop_duplicates()
races = pd.read_csv(f"{D}/races.csv")
ap = ap.merge(shots0, on=["race_id","athlete_id","bout"]).merge(races[["race_id","format"]], on="race_id")
ap["rb"] = ap.race_id + "_" + ap.bout.astype(str)
ap = ap.dropna(subset=["hr_end10","hr_start","v_last60","v_last120","v_mean"]).reset_index(drop=True)

for fmt, g in ap.groupby("format"):
    g = g.reset_index(drop=True)
    cl = dict(cov_type="cluster", cov_kwds={"groups": g.race_id.factorize()[0]})
    print(f"\n=== {fmt} | n={len(g)} | courses={g.race_id.nunique()} ===")
    for col, win in [("v_last60", 60), ("v_last120", 120)]:
        m = smf.ols(f"hr_end10 ~ {col} + v_mean + C(rb) + C(athlete_id)", g).fit(**cl)
        b, lo, hi = m.params[col], *m.conf_int().loc[col]
        cost = lambda x: win / g[col].mean() / x if x > 0 else np.nan
        print(f"{col:9s} pente {b:5.2f} bpm/(m/s) IC[{lo:.2f};{hi:.2f}] "
              f"-> coût {cost(b):.2f} s/bpm (IC {cost(hi):.2f} à {cost(lo):.2f})")

# ---------- B) l'effet FC sur le tir est-il individuel ou commun au passage ? ----------
df = pd.read_parquet("shots_features.parquet")
df["stage"] = pd.to_numeric(df["stage"].astype(str).str.extract(r"(\d+)")[0])
d = df.dropna(subset=["setup_s","hr_pre_pct"]).copy()
d["setup_c"] = d.setup_s - d.groupby("athlete_id").setup_s.transform("mean")
d["hr_c"]    = d.hr_pre_pct - d.groupby("athlete_id").hr_pre_pct.transform("mean")
d["hr_grp"]  = d.groupby(["race_id","bout"]).hr_c.transform("mean")   # part commune au passage
d["hr_rel"]  = d.hr_c - d.hr_grp                                      # part individuelle
print("\nSD hr_c", d.hr_c.std().round(4), "| SD commune", d.hr_grp.std().round(4),
      "| SD individuelle", d.hr_rel.std().round(4))

f = ("hit ~ C(position) + bout + setup_c + hr_grp + hr_rel + I(hr_rel**2)"
     " + station_wind_ms + C(athlete_id)")
m = smf.logit(f, d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d.race_id.factorize()[0]})
t = m.summary2().tables[1]
print(t[~t.index.str.startswith("C(athlete_id)")].round(3))


mor = pd.read_csv(f"{D}/morning_hr.csv")
mor["morn_c"] = mor.morning_hr_bpm - mor.groupby("athlete_id").morning_hr_bpm.transform("mean")
d2 = d.merge(mor[["date","athlete_id","morn_c"]], on=["date","athlete_id"], how="left").dropna(subset=["morn_c"])
f2 = ("hit ~ C(position) + bout + setup_c + hr_grp + hr_rel + morn_c"
      " + station_wind_ms + C(athlete_id)")
for name, dd in [("tous", d2), ("sprint+poursuite+mass", d2[d2.format != "individual"]),
                 ("individuelle", d2[d2.format == "individual"])]:
    m = smf.logit(f2, dd).fit(disp=0, cov_type="cluster", cov_kwds={"groups": dd.race_id.factorize()[0]})
    print(name, "| hr_rel", round(m.params["hr_rel"], 2), m.conf_int().loc["hr_rel"].round(2).tolist(),
          "| morn_c", round(m.params["morn_c"], 3))