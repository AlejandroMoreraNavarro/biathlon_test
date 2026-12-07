import numpy as np, pandas as pd, statsmodels.formula.api as smf
D = "candidate/data"
df = pd.read_parquet("shots_features.parquet"); races = pd.read_csv(f"{D}/races.csv")

# 0. cohérence données / simulateur
print(sorted(df.bout.unique()), df.position.unique())
print(df.groupby(["format", "bout"]).position.agg(lambda s: s.value_counts().to_dict()))  # vs LAY
print(races.groupby("format").station_wind_ms.describe().round(2))                        # plage de vent
print("manquants:", df[["setup_s", "hr_pre_pct"]].isna().mean().round(3).to_dict())
print(df.assign(miss=df.hr_pre_pct.isna() | df.setup_s.isna()).groupby("miss").hit.mean().round(3))
print(df.setup_s.describe().round(1)); print(df.hr_pre_pct.describe().round(3))

# 1. base de temps HR : 10 s avant l'arrivée doivent être 'ski', 3 s après 'range'
bt = df.drop_duplicates(["race_id", "athlete_id", "bout"]); out = []
for fmt, rid in races.groupby("format").race_id.first().items():
    ts = pd.read_parquet(f"{D}/timeseries/{rid}.parquet", columns=["athlete_id", "t_s", "sector"])
    sec = {a: x.set_index("t_s").sector for a, x in ts.groupby("athlete_id")}
    for r in bt[bt.race_id == rid].itertuples():
        s = sec.get(r.athlete_id)
        if s is None: continue
        a = r.range_arrival_race_s
        pre, post = s[(s.index >= a - 10) & (s.index < a)], s[(s.index >= a) & (s.index < a + 3)]
        out.append((fmt, (pre == "ski").mean() if len(pre) else np.nan,
                    (post == "range").mean() if len(post) else np.nan))
print(pd.DataFrame(out, columns=["fmt", "pre_ski", "post_range"]).groupby("fmt").mean().round(3))

# 2. modèle exact : SE naïfs vs cluster-bout
d = df.dropna(subset=["setup_s", "hr_pre_pct"]).copy()
d["setup_c"] = d.setup_s - d.groupby("athlete_id").setup_s.transform("mean")
d["hr_c"] = d.hr_pre_pct - d.groupby("athlete_id").hr_pre_pct.transform("mean")
d["hr_grp"] = d.groupby(["race_id", "bout"]).hr_c.transform("mean"); d["hr_rel"] = d.hr_c - d.hr_grp
d["wc"] = d.station_wind_ms - d.station_wind_ms.mean()
d["bout_id"] = d.race_id + "_" + d.athlete_id + "_" + d.bout.astype(str)
F = "hit ~ 0 + C(athlete_id) + C(position) + bout + setup_c + hr_grp + hr_rel + C(athlete_id):wc"
grp = d.bout_id.factorize()[0]
m0 = smf.logit(F, d).fit(disp=0, maxiter=200)
m1 = smf.logit(F, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": grp})
kw = ["C(position)[T.standing]", "bout", "setup_c", "hr_grp", "hr_rel"]
print(pd.DataFrame({"coef": m0.params[kw], "SE naïf": m0.bse[kw], "SE cluster bout": m1.bse[kw]}).round(4))

# 3. surdispersion (Pearson, sans correction de ddl) + dépendance intra-bout
d["p"] = m0.predict(d)
for lvl in (["bout_id"], ["race_id", "athlete_id"]):
    a = d.groupby(lvl).agg(y=("hit", "sum"), mu=("p", "sum"), v=("p", lambda p: (p * (1 - p)).sum()))
    print(lvl, "phi =", round(((a.y - a.mu)**2).sum() / a.v.sum(), 3))
dd = d.dropna(subset=["prev_hit"])
mp = smf.logit(F + " + prev_hit", dd).fit(disp=0, maxiter=200, cov_type="cluster",
                                          cov_kwds={"groups": dd.bout_id.factorize()[0]})
print("prev_hit:", round(mp.params["prev_hit"], 3), "SE", round(mp.bse["prev_hit"], 3))

# 4. endogénéité du setup
bt2 = d.groupby(["race_id", "athlete_id", "bout"], as_index=False).agg(
    hits=("hit", "sum"), setup_c=("setup_c", "first"), hr_rel=("hr_rel", "first"), hr_grp=("hr_grp", "first"),
    wind=("station_wind_ms", "first"), stand=("position", lambda s: (s == "standing").mean()),
    fmt=("format", "first")).sort_values(["race_id", "athlete_id", "bout"])
bt2["prev_hits"] = bt2.groupby(["race_id", "athlete_id"]).hits.shift(1)
z = bt2.dropna(subset=["prev_hits"])
r = smf.ols("setup_c ~ prev_hits + hr_rel + hr_grp + wind + stand + bout + C(fmt)", z).fit(
    cov_type="cluster", cov_kwds={"groups": z.race_id.factorize()[0]})
print("\nsetup_c expliqué par :\n", r.summary2().tables[1].loc[["prev_hits", "hr_rel", "hr_grp", "wind", "stand", "bout"],
                                                              ["Coef.", "Std.Err.", "P>|z|"]].round(3))
d["rb"] = d.race_id + "_" + d.bout.astype(str)
for lab, f in (("sans FE course×bout", "hit ~ 0 + C(athlete_id) + C(position) + bout + setup_c + hr_rel"),
               ("avec FE course×bout", "hit ~ 0 + C(athlete_id) + C(rb) + setup_c + hr_rel")):
    mm = smf.logit(f, d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": grp})
    print(f"{lab}: setup_c {mm.params['setup_c']:+.4f} (SE {mm.bse['setup_c']:.4f}) | "
          f"hr_rel {mm.params['hr_rel']:+.2f} (SE {mm.bse['hr_rel']:.2f})")