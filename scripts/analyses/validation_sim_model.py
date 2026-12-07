import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

AK, TEST_STAGES, B = "ATH426", [5, 6, 7, 8, 9], 2000
df = pd.read_parquet("shots_features.parquet")
df["stage"] = pd.to_numeric(df["stage"].astype(str).str.extract(r"(\d+)")[0])
d0 = df.dropna(subset=["setup_s", "hr_pre_pct"]).copy()
sig = lambda z: np.clip(1 / (1 + np.exp(-z)), 1e-4, 1 - 1e-4)

def eb(est, se, floor):                       # copie de simulateur.py (entrées numpy)
    mu = est.mean(); tau2 = max(est.var() - (se**2).mean(), floor)
    Bf = tau2 / (tau2 + se**2)
    return mu + Bf * (est - mu), np.sqrt(Bf) * se

def prep(tr, te):                             # centrages TRAIN seulement
    tr = tr.copy(); te = te[te.athlete_id.isin(tr.athlete_id.unique())].copy()
    ms, mh = tr.groupby("athlete_id").setup_s.mean(), tr.groupby("athlete_id").hr_pre_pct.mean()
    wbar = tr.station_wind_ms.mean()
    for x in (tr, te):
        x["setup_c"] = x.setup_s - x.athlete_id.map(ms)
        x["hr_c"] = x.hr_pre_pct - x.athlete_id.map(mh)
        x["hr_grp"] = x.groupby(["race_id", "bout"]).hr_c.transform("mean")  # réalisé (indispo ex ante)
        x["hr_rel"] = x.hr_c - x.hr_grp
        x["wc"] = x.station_wind_ms - wbar
        x["stand"] = (x.position == "standing").astype(float)
    return tr, te

def fit_pred(tr, te, pos, wind, st, hr):
    terms = ["0 + C(athlete_id)"]
    if pos: terms += ["C(position)", "bout"]
    if wind: terms += ["C(athlete_id):wc"]
    if st: terms += ["setup_c"]
    if hr: terms += ["hr_grp", "hr_rel"]
    m = smf.logit("hit ~ " + " + ".join(terms), tr).fit(disp=0, maxiter=200)
    ids = sorted(tr.athlete_id.unique())
    def sh(pat):
        k = [pat.format(a=a) for a in ids]
        est, se = m.params.reindex(k), m.bse.reindex(k)
        return pd.Series(eb(est.fillna(est.mean()).values, se.fillna(se.max()).values, 1e-6)[0], ids)
    lg = te.athlete_id.map(sh("C(athlete_id)[{a}]")).values.astype(float)
    if pos: lg = lg + m.params["C(position)[T.standing]"] * te.stand.values + m.params["bout"] * te.bout.values
    if wind: lg = lg + te.athlete_id.map(sh("C(athlete_id)[{a}]:wc")).values * te.wc.values
    z = np.zeros(len(te))
    c = {"set": m.params["setup_c"] * te.setup_c.values if st else z,
         "rel": m.params["hr_rel"] * te.hr_rel.values if hr else z,
         "grp": m.params["hr_grp"] * te.hr_grp.values if hr else z}
    return lg, c

SPECS = {"athlete": (0, 0, 0, 0), "athlete+vent": (0, 1, 0, 0), "ath+pos+bout": (1, 0, 0, 0),
         "ath+pos+bout+vent": (1, 1, 0, 0), "+setup": (1, 1, 1, 0), "+hr": (1, 1, 0, 1),
         "sim complet (réalisé)": (1, 1, 1, 1)}
rows = []
for k in TEST_STAGES:
    tr, te = prep(d0[d0.stage < k], d0[d0.stage == k])
    R_ = pd.DataFrame({"race_id": te.race_id.values, "athlete_id": te.athlete_id.values,
                       "y": te.hit.values.astype(float), "stage": k})
    for name, s in SPECS.items():
        lg, c = fit_pred(tr, te, *s)
        R_[name] = sig(lg + c["set"] + c["rel"] + c["grp"])
        if name == "sim complet (réalisé)":   # = ce que le simulateur utilise en baseline
            R_["sim déployé"] = sig(lg); R_["lg_dep"] = lg
            for kk in c: R_["c_" + kk] = c[kk]
    rows.append(R_); print("fold", k, "ok", len(te))
R = pd.concat(rows, ignore_index=True); y = R.y.values
names = list(SPECS) + ["sim déployé"]

LL = pd.DataFrame({n: -(y * np.log(R[n]) + (1 - y) * np.log(1 - R[n])) for n in names})
print("\nOOS poolé :", len(R), "tirs")
print(pd.DataFrame({"logloss": LL.mean(), "brier": {n: ((y - R[n])**2).mean() for n in names},
                    "auc": {n: roc_auc_score(y, R[n]) for n in names},
                    "préd-obs": {n: R[n].mean() - y.mean() for n in names}}).round(4))

# IC bootstrap par course (Δ log-loss ; <0 = mieux)
LL["race_id"] = R.race_id.values
g = LL.groupby("race_id")[names].sum(); cnt = LL.groupby("race_id").size().values
idx = np.random.default_rng(0).integers(0, len(g), (B, len(g)))
boot = g.values[idx].sum(1) / cnt[idx].sum(1)[:, None]; col = {n: i for i, n in enumerate(names)}
pt = LL[names].mean()
print("\nΔ log-loss (a vs b), IC 95 % bootstrap par course")
for a, b in [("athlete+vent", "athlete"), ("ath+pos+bout", "athlete"), ("ath+pos+bout+vent", "ath+pos+bout"),
             ("+setup", "ath+pos+bout+vent"), ("+hr", "ath+pos+bout+vent"),
             ("sim complet (réalisé)", "ath+pos+bout+vent"), ("sim déployé", "athlete+vent")]:
    dl = boot[:, col[a]] - boot[:, col[b]]
    print(f"{a:24s} vs {b:20s} {pt[a]-pt[b]:+.4f} [{np.percentile(dl,2.5):+.4f} ; {np.percentile(dl,97.5):+.4f}]")

# pentes de recalibration OOS des termes setup / hr_rel / hr_grp (1 = transfert, 0 = rien)
gl = sm.GLM(R.y, R[["c_set", "c_rel", "c_grp"]], family=sm.families.Binomial(), offset=R.lg_dep
            ).fit(cov_type="cluster", cov_kwds={"groups": R.race_id.factorize()[0]})
print("\nPentes OOS (cluster course)\n", pd.DataFrame({"pente": gl.params, "SE": gl.bse}).round(2))

R["dec"] = pd.qcut(R["sim déployé"], 10, duplicates="drop")
print("\nCalibration sim déployé\n", R.groupby("dec", observed=True).agg(
    pred=("sim déployé", "mean"), obs=("y", "mean"), n=("y", "size")).round(3))
print("\nÅkerman par étape\n", R[R.athlete_id == AK].groupby("stage").agg(
    dep=("sim déployé", "mean"), obs=("y", "mean"), n=("y", "size")).round(3))