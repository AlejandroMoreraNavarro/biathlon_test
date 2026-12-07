# scripts/bench_gbm.py  (NON exécuté)
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

df = pd.read_parquet("shots_features.parquet")
df["stage"] = pd.to_numeric(df["stage"].astype(str).str.extract(r"(\d+)")[0])
d0 = df.dropna(subset=["setup_s", "hr_pre_pct"]).copy()
d0["stand"] = (d0.position == "standing").astype(int)
d0["fmt"] = d0.format.astype("category").cat.codes
d0["ath"] = d0.athlete_id.astype("category").cat.codes
FEATS = ["ath", "stand", "bout", "fmt", "station_wind_ms", "setup_c", "hr_c"]
cat_mask = [f in ("ath", "fmt") for f in FEATS]
clip = lambda p: np.clip(p, 1e-4, 1 - 1e-4)

rows = []
for k in [5, 6, 7, 8, 9]:
    tr = d0[d0.stage < k].copy(); te = d0[d0.stage == k].copy()
    te = te[te.athlete_id.isin(tr.athlete_id.unique())].copy()
    for c, n in [("setup_s", "setup_c"), ("hr_pre_pct", "hr_c")]:
        mu = tr.groupby("athlete_id")[c].mean()
        tr[n] = tr[c] - tr.athlete_id.map(mu); te[n] = te[c] - te.athlete_id.map(mu)
    out = pd.DataFrame({"stage": k, "y": te.hit.values, "race_id": te.race_id.values})
    out["athlete"] = clip(smf.logit("hit ~ C(athlete_id)", tr).fit(disp=0).predict(te)).values
    f_simple = "hit ~ C(athlete_id) + C(position) + bout + C(format) + station_wind_ms + setup_c + hr_c"
    out["logit simple"] = clip(smf.logit(f_simple, tr).fit(disp=0, maxiter=200).predict(te)).values
    f_nolev = "hit ~ C(athlete_id) + C(position) + bout + C(format) + station_wind_ms"
    out["logit sans setup/FC"] = clip(smf.logit(f_nolev, tr).fit(disp=0, maxiter=200).predict(te)).values
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_depth=3,
                                        l2_regularization=1.0, categorical_features=cat_mask,
                                        random_state=0).fit(tr[FEATS], tr.hit)
    out["GBM"] = clip(gb.predict_proba(te[FEATS])[:, 1])
    rows.append(out)
R = pd.concat(rows, ignore_index=True); y = R.y.values
names = ["athlete", "logit sans setup/FC", "logit simple", "GBM"]
print(len(R), "tirs OOS")
print(pd.DataFrame({"logloss": {n: log_loss(y, R[n]) for n in names},
                    "auc": {n: roc_auc_score(y, R[n]) for n in names}}).round(4))
print(R.groupby("stage").apply(lambda g: pd.Series({n: log_loss(g.y, g[n]) for n in names})).round(4))