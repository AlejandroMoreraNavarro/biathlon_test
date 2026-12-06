# scripts/modele_tir.py  
"""Modèle de succès au tir : logit par balle.
hit ~ athlète + position + bout + format + vent + setup_c + hr_c
setup_c / hr_c = écart à la moyenne de l'athlète (centrage sur le jeu d'entraînement)."""
import json
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.metrics import (log_loss, roc_auc_score, brier_score_loss, accuracy_score,
                             balanced_accuracy_score, average_precision_score, recall_score)

FEATURES = "shots_features.parquet"
MODEL_PATH = "modele_tir.json"
FORMULA = ("hit ~ C(athlete_id) + C(position) + bout + C(format) + station_wind_ms"
           " + setup_c + hr_c")
# positions par passage (bout 1-based), vérifié sur les données (script B)
LAYOUT = {"individual": ["prone", "standing", "prone", "standing"],
          "sprint": ["prone", "standing"],
          "pursuit": ["prone", "prone", "standing", "standing"],
          "mass_start": ["prone", "prone", "standing", "standing"]}
clip = lambda p: np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)


def load_data(path=FEATURES):
    df = pd.read_parquet(path)
    df["stage"] = pd.to_numeric(df["stage"].astype(str).str.extract(r"(\d+)")[0])
    return df.dropna(subset=["setup_s", "hr_pre_pct"]).copy()


def centering(tr):
    """Moyennes par athlète (setup en s, FC en fraction de FCmax)."""
    return {c: tr.groupby("athlete_id")[c].mean().to_dict() for c in ("setup_s", "hr_pre_pct")}


def apply_centering(x, mu):
    x = x.copy()
    x["setup_c"] = x.setup_s - x.athlete_id.map(mu["setup_s"])
    x["hr_c"] = x.hr_pre_pct - x.athlete_id.map(mu["hr_pre_pct"])
    return x


def fit(tr_raw):
    mu = centering(tr_raw)
    m = smf.logit(FORMULA, apply_centering(tr_raw, mu)).fit(disp=0, maxiter=200)
    return m, mu


def to_dict(m, mu):
    """Coefficients + niveau d'athlète (Intercept + effet) avec son SE, pour le simulateur."""
    p, V = m.params, m.cov_params()
    ath = {}
    for k in p.index:
        if k.startswith("C(athlete_id)[T."):
            a = k[len("C(athlete_id)[T."):-1]
            var = V.loc["Intercept", "Intercept"] + V.loc[k, k] + 2 * V.loc["Intercept", k]
            ath[a] = (float(p["Intercept"] + p[k]), float(np.sqrt(max(var, 0))))
    for a in mu["setup_s"]:                       # athlète de référence (pas de dummy)
        ath.setdefault(a, (float(p["Intercept"]), float(np.sqrt(V.loc["Intercept", "Intercept"]))))
    return {"params": {k: float(v) for k, v in p.items()}, "mu": mu, "ath": ath}


def save_model(m, mu, path=MODEL_PATH):
    json.dump(to_dict(m, mu), open(path, "w"), indent=1)


def load_model(path=MODEL_PATH):
    return json.load(open(path))


def predict_hit(model, athlete_id, position, bout, fmt, wind_ms, setup_s, hr_pct):
    """P(touche). position: 'prone'/'standing'; bout: 1-based; setup_s en s;
    hr_pct = FC pré-tir / FCmax (ex 0.92). setup_s et hr_pct peuvent être des tableaux numpy."""
    p, mu = model["params"], model["mu"]
    if athlete_id not in mu["setup_s"]:
        raise KeyError(f"athlète inconnu : {athlete_id}")
    lg = (p["Intercept"] + p.get(f"C(athlete_id)[T.{athlete_id}]", 0.0)   # 0 = niveau de référence
          + p.get(f"C(position)[T.{position}]", 0.0) + p["bout"] * bout
          + p.get(f"C(format)[T.{fmt}]", 0.0) + p["station_wind_ms"] * wind_ms
          + p["setup_c"] * (setup_s - mu["setup_s"][athlete_id])
          + p["hr_c"] * (hr_pct - mu["hr_pre_pct"][athlete_id]))
    return 1 / (1 + np.exp(-lg))


def evaluate(d):
    """Train = étapes <= 7, test = étapes >= 8 (athlètes vus au train), centrage train seul."""
    tr0 = d[d.stage <= 7]
    te0 = d[(d.stage >= 8) & d.athlete_id.isin(tr0.athlete_id.unique())]
    mu = centering(tr0)
    tr, te = apply_centering(tr0, mu), apply_centering(te0, mu)
    m = smf.logit(FORMULA, tr).fit(disp=0, maxiter=200)
    m_ath = smf.logit("hit ~ C(athlete_id)", tr).fit(disp=0)
    rows = {}
    for nm, x in (("train", tr), ("test", te)):
        for mn, mod in (("athlete seul", m_ath), ("logit simple", m)):
            p, y = clip(mod.predict(x)), x.hit.values
            rows[(nm, mn)] = dict(logloss=log_loss(y, p), brier=brier_score_loss(y, p),
                                  auc=roc_auc_score(y, p), acc_0_5=accuracy_score(y, p > .5),
                                  pred_moy=p.mean(), obs_moy=y.mean())
    print(pd.DataFrame(rows).T.round(4))
    print("accuracy 'toujours touché' (test) :", round(te.hit.mean(), 4))

    te = te.assign(p=clip(m.predict(te)))
    thr = tr.hit.mean(); yhat = (te.p > thr).astype(int)
    print("balanced acc:", round(balanced_accuracy_score(te.hit, yhat), 3),
          "| recall des ratés:", round(recall_score(1 - te.hit, 1 - yhat), 3))
    print("PR-AUC (raté):", round(average_precision_score(1 - te.hit, 1 - te.p), 3),
          "| taux de ratés de base:", round(1 - te.hit.mean(), 3))
    te["dec"] = pd.qcut(te.p, 10, labels=False, duplicates="drop")
    print("taux de ratés, décile le + risqué vs le - risqué:",
          round(1 - te[te.dec == te.dec.min()].hit.mean(), 3), "vs",
          round(1 - te[te.dec == te.dec.max()].hit.mean(), 3))
    b = te.groupby(["race_id", "athlete_id", "bout"]).agg(
        fautes=("hit", lambda s: 5 - s.sum()), prev=("p", lambda s: (1 - s).sum()))
    print("fautes/passage : MAE", round((b.fautes - b.prev).abs().mean(), 3),
          "| biais", round((b.prev - b.fautes).mean(), 3))


def main():
    d = load_data()
    evaluate(d)
    m, mu = fit(d)                                   # modèle final : tout l'historique
    save_model(m, mu)
    model = load_model()
    # contrôle : predict_hit manuel == statsmodels
    dc = apply_centering(d, mu).sample(200, random_state=0)
    man = np.array([predict_hit(model, r.athlete_id, r.position, r.bout, r.format,
                                r.station_wind_ms, r.setup_s, r.hr_pre_pct) for r in dc.itertuples()])
    assert np.allclose(man, m.predict(dc), atol=1e-8), "predict_hit != statsmodels"
    print("contrôle predict_hit OK ; modèle sauvegardé dans", MODEL_PATH)
    print(m.params.loc[lambda s: ~s.index.str.startswith("C(athlete_id)")].round(4))


if __name__ == "__main__":
    main()