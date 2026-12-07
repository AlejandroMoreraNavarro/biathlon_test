import glob
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

D = "candidate/data"
races = pd.read_csv(f"{D}/races.csv", parse_dates=["date"])
ath = pd.read_csv(f"{D}/athletes.csv").set_index("athlete_id")
L = pd.read_parquet("loops.parquet"); loads = pd.read_parquet("loads.parquet")

# ---- 1. vitesse sur fenêtres de fin de boucle ----
rows = []
for fp in sorted(glob.glob(f"{D}/timeseries/R*.parquet")):
    t = pd.read_parquet(fp).sort_values(["athlete_id", "t_s"]); rid = t.race_id.iloc[0]
    t["seg"] = (t.sector != t.groupby("athlete_id").sector.shift()).groupby(t.athlete_id).cumsum()
    for (a, s), g in t[t.sector == "ski"].groupby(["athlete_id", "seg"]):
        if len(g) < 150: continue
        d = g.set_index("t_s").gps_distance_m; te = g.t_s.iloc[-1]
        def sp(t0, t1):
            x = d.loc[t0:t1].dropna()
            return (x.iloc[-1] - x.iloc[0]) / (x.index[-1] - x.index[0]) if len(x) > 10 else np.nan
        rows.append((rid, a, s, sp(te - 60, te), sp(te - 135, te - 15)))
V = pd.DataFrame(rows, columns=["race_id", "athlete_id", "seg", "v60", "vlag"])
M = L.merge(V, on=["race_id", "athlete_id", "seg"]).dropna(subset=["v60", "vlag"])
for c in ["v60", "vlag"]:
    M["l" + c] = np.log(M[c]); M["l" + c + "_rel"] = M["l" + c] - M.groupby("rl")["l" + c].transform("mean")
print("n boucles:", len(M), "| corr(lsp_rel, lv60_rel):", M.lsp_rel.corr(M.lv60_rel).round(2))

def slope(g, x):
    cols = ["hr_end", x]
    z = (g[cols] - g.groupby("ar")[cols].transform("mean")).assign(rl=g.rl.values, race_id=g.race_id.values)
    m = smf.ols(f"hr_end ~ {x} + C(rl) - 1", z).fit(cov_type="cluster",
                cov_kwds={"groups": pd.factorize(z.race_id)[0]})
    b, se = m.params[x], m.bse[x]; T = g.dur.mean()
    return f"b={b:6.1f} (SE {se:4.1f}) -> {T/b:5.2f} s/bpm [{T/(b+1.96*se):.2f} ; {T/(b-1.96*se):.2f}]"

print("\n=== intra athlète-course, tous coureurs puis Åkerman seul ===")
for fmt, g in M.groupby("format"):
    print(f"\n{fmt}")
    for x in ["lsp_rel", "lv60_rel", "lvlag_rel"]:
        print(f"  {x:10s} tous : {slope(g, x)}")
    ga = g[g.athlete_id == "ATH426"]
    if len(ga) > 40: print(f"  {'lv60_rel':10s} ATH426: {slope(ga, 'lv60_rel')}")

# ---- 2. fatigue : performance, effets fixes athlète + course ----
P = L.groupby(["race_id", "athlete_id"]).lsp_rel.mean().rename("perf").reset_index()
r = races.sort_values("date").reset_index(drop=True); r["prev"] = r.race_id.shift()
m = pd.read_csv(f"{D}/morning_hr.csv", parse_dates=["date"]).merge(r[["race_id", "date", "prev"]], on="date")
X = (m.merge(P, on=["race_id", "athlete_id"])
      .merge(loads.rename(columns={"race_id": "prev", "load": "load_prev"}), on=["prev", "athlete_id"]))
def tw(df, c):  # centrage athlète + course
    return df[c] - df.groupby("athlete_id")[c].transform("mean") - df.groupby("race_id")[c].transform("mean") + df[c].mean()
for c in ["perf", "morning_hr_bpm", "load_prev"]: X[c + "_t"] = tw(X, c)
print("\n=== fatigue (centrage athlète+course) ; SD load_prev_t :", X.load_prev_t.std().round(2),
      "| SD morning_hr_t :", X.morning_hr_bpm_t.std().round(2), "| SD perf_t (%):", (X.perf_t.std()*100).round(2))
for lab, f_ in [("morning_hr ~ load_prev", "morning_hr_bpm_t ~ load_prev_t"),
                ("perf ~ load_prev", "perf_t ~ load_prev_t"),
                ("perf ~ morning_hr (même jour)", "perf_t ~ morning_hr_bpm_t")]:
    mm = smf.ols(f_, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(X.athlete_id)[0]})
    k = mm.params.index[1]
    print(f"{lab:32s} b={mm.params[k]:+.5f} (SE {mm.bse[k]:.5f}) t={mm.tvalues[k]:+.1f}")