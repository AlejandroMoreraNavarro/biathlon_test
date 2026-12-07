# scripts/modele_ski2.py
import pandas as pd, numpy as np, statsmodels.formula.api as smf
from scipy.stats import spearmanr
D = "candidate/data"
res = pd.read_csv(f"{D}/results.csv"); races = pd.read_csv(f"{D}/races.csv")
sites = pd.read_csv(f"{D}/sites.csv"); ath = pd.read_csv(f"{D}/athletes.csv")
print(ath[ath.athlete_id == "ATH426"].T)                      # sa FC max, masse, CP, altitude de résidence

mc = [c for c in res.columns if c.startswith("misses_bout")]
res[mc] = res[mc].fillna(0)
df = (res[res.status == "FIN"]
      .merge(races[["race_id", "stage", "format", "site"]], on="race_id")
      .merge(sites[["site", "stadium_altitude_m"]], on="site")
      .merge(ath[["athlete_id", "residence_altitude_m"]], on="athlete_id"))
df["stage"] = pd.to_numeric(df.stage.astype(str).str.extract(r"(\d+)")[0])
pen_pursuit = sum((4 + 17.1 * df[c]) * (df[c] > 0) for c in mc)   # approximation
df["ski_s"] = np.where(df.format == "individual", df.time_s - 60 * df.misses_total, df.time_s - pen_pursuit)
df["ly"] = np.log(df.ski_s)
df["dz"] = np.maximum(0, df.stadium_altitude_m - df.residence_altitude_m) / 1000
print(df.groupby("format").ski_s.describe().round(0))
print("dz:", df.dz.describe().round(2).to_dict())

def athlete_eff(m, ids):
    return pd.Series({a: m.params.get(f"C(athlete_id)[T.{a}]", 0.0) for a in ids})

out = {}
for fmt, g in df.groupby("format"):
    tr, te = g[g.stage <= 7].copy(), g[g.stage >= 8].copy()
    te = te[te.athlete_id.isin(tr.athlete_id)]
    cl = dict(cov_type="cluster", cov_kwds={"groups": tr.race_id.factorize()[0]})
    m0 = smf.ols("ly ~ C(race_id) + C(athlete_id)", tr).fit()
    m1 = smf.ols("ly ~ C(race_id) + C(athlete_id) + dz", tr).fit(**cl)
    te["rel"] = te.ly - te.groupby("race_id").ly.transform("mean")        # temps relatif réel
    ea = athlete_eff(m0, te.athlete_id.unique()); eb = athlete_eff(m1, te.athlete_id.unique())
    te["p0"] = te.athlete_id.map(ea); te["p1"] = te.athlete_id.map(eb) + m1.params["dz"] * te.dz
    for k in ["p0", "p1"]:
        te[k] = te[k] - te.groupby("race_id")[k].transform("mean")
    rm = lambda k: np.sqrt(((te.rel - te[k]) ** 2).mean())
    rho = lambda k: te.groupby("race_id").apply(lambda x: spearmanr(x.rel, x[k])[0]).mean()
    lo, hi = m1.conf_int().loc["dz"]
    print(f"\n{fmt}: n_train={len(tr)} n_test={len(te)} | dz coef {m1.params['dz']:.4f} IC[{lo:.4f};{hi:.4f}]"
          f" (par 1000 m d'écart d'altitude)")
    print(f"  RMSE relatif  athlète seul {rm('p0'):.4f} | + dz {rm('p1'):.4f}")
    print(f"  rho de rang   athlète seul {rho('p0'):.3f} | + dz {rho('p1'):.3f}")
    print(f"  SD résiduelle (train) {np.sqrt(m1.scale):.4f}  (bruit pour le simulateur)")