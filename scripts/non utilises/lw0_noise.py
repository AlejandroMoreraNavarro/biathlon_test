# scripts/lw0_noise.py  
import glob, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")

D = "candidate/data"; AK = "ATH426"
L = pd.read_parquet("loops2.parquet")
rows = []
for fp in sorted(glob.glob(f"{D}/timeseries/R*.parquet")):
    t = pd.read_parquet(fp).sort_values(["athlete_id", "t_s"]); rid = t.race_id.iloc[0]
    t["seg"] = (t.sector != t.groupby("athlete_id").sector.shift()).groupby(t.athlete_id).cumsum()
    for (a, s), g in t[t.sector == "ski"].groupby(["athlete_id", "seg"]):
        if len(g) < 240: continue
        w = g.tail(60)
        v = w.gps_speed_ms.to_numpy(dtype=float)
        if np.isfinite(v).sum() < 42: continue
        d = w.gps_distance_m.dropna()
        if len(d) < 42: continue
        v_dist = (d.iloc[-1] - d.iloc[0]) / (w.t_s.loc[d.index[-1]] - w.t_s.loc[d.index[0]])
        sm = pd.Series(v).rolling(5, center=True, min_periods=3).mean().to_numpy()
        res = v - sm
        sig = np.nanstd(res) / np.sqrt(0.8)            # bruit blanc 1 Hz supposé
        rows.append((rid, a, s, np.nanmean(v), np.nanmean(sm), v_dist, sig))
V = pd.DataFrame(rows, columns=["race_id", "athlete_id", "seg", "v_raw", "v_sm", "v_dist", "sig_hf"])
M = L.merge(V, on=["race_id", "athlete_id", "seg"]).dropna().reset_index(drop=True)
M["ath_race"] = M.ar
for c in ["v_raw", "v_sm", "v_dist"]:
    x = np.log(M[c]); M["l_" + c] = x - x.groupby(M.rl).transform("mean")
M["l_avg"] = (M.l_raw if "l_raw" in M else (M.l_v_raw + M.l_v_dist) / 2)
print("n boucles:", len(M))

print("\n=== 1. SD de lw0 (%), selon la mesure ===")
for c in ["l_v_raw", "l_v_sm", "l_v_dist"]:
    print(f"  {c:9s} SD total {M[c].std()*100:.2f}")
print("  ancien lw0 (loops2) :", round(M.lw0.std() * 100, 2))

print("\n=== 2. bruit de mesure ===")
dif = (M.l_v_raw - M.l_v_dist)
print(f"  SD(raw - dist) = {dif.std()*100:.2f} % | corr(raw, dist) = {M.l_v_raw.corr(M.l_v_dist):.3f}")
rel_noise = (M.sig_hf / np.sqrt(60) / M.v_raw)
print(f"  bruit HF sur moyenne 60 s (bruit blanc supposé): médiane {rel_noise.median()*100:.2f} % | "
      f"RMS {np.sqrt((rel_noise**2).mean())*100:.2f} %")
print(f"  SD de lw0 corrigée du bruit HF: {np.sqrt(max(M.l_v_raw.var() - (rel_noise**2).mean(), 0))*100:.2f} %")
print(f"  SD de lw0 corrigée via (raw-dist)/sqrt2: "
      f"{np.sqrt(max(M.l_v_raw.var() - dif.var()/2, 0))*100:.2f} %  (suppose erreurs indépendantes et égales)")

print("\n=== 3. décomposition de la variance de log v60 (%) ===")
for c in ["l_v_raw", "l_v_dist"]:
    x = M[c]
    tot = x.std()
    w_ath = (x - x.groupby(M.athlete_id).transform("mean")).std()
    w_ar = (x - x.groupby(M.ar).transform("mean")).std()
    ak = M[M.athlete_id == AK]
    print(f"  {c:9s} total {tot*100:.2f} | intra-athlète {w_ath*100:.2f} | intra athlète-course {w_ar*100:.2f}"
          f" | Åkerman (intra) {(ak[c]-ak[c].mean()).std()*100:.2f}  (n={len(ak)})")
print("  par format, intra-athlète (raw):",
      {f: round((g.l_v_raw - g.l_v_raw.groupby(g.athlete_id).transform('mean')).std()*100, 2)
       for f, g in M.groupby("format")})

print("\n=== 4. pente pooled de lw0 selon la mesure (autres fenêtres inchangées) ===")
def fit(g, x, spec):
    cl = pd.factorize(g.race_id)[0]
    if spec == "A":
        return smf.ols(f"hr_end ~ {x} + lw1 + lw2 + lw3 + hr_start + C(rl) + C(athlete_id)", g).fit(
            cov_type="cluster", cov_kwds={"groups": cl})
    cols = ["hr_end", x, "lw1", "lw2", "lw3", "hr_start"]
    z = (g[cols] - g.groupby("ar")[cols].transform("mean")).assign(rl=g.rl.values)
    return smf.ols(f"hr_end ~ {x} + lw1 + lw2 + lw3 + hr_start + C(rl) - 1", z).fit(
        cov_type="cluster", cov_kwds={"groups": cl})
M["l_mix"] = (M.l_v_raw + M.l_v_dist) / 2
for spec in ["A", "B"]:
    for x in ["l_v_raw", "l_v_sm", "l_v_dist", "l_mix"]:
        m = fit(M, x, spec); b, se = m.params[x], m.bse[x]
        print(f"  spec {spec} {x:9s}: b={b:5.1f} (SE {se:3.1f}) -> {60/b:4.2f} s/bpm | "
              f"Δlog v pour +3 bpm = {3/b*100:4.1f} %")