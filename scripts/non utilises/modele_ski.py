import pandas as pd, numpy as np, statsmodels.formula.api as smf
D = "candidate/data"
ap = pd.read_parquet("approaches.parquet")
shots = pd.read_csv(f"{D}/shots.csv", usecols=["race_id","athlete_id","bout"]).drop_duplicates()
races = pd.read_csv(f"{D}/races.csv")
sites = pd.read_csv(f"{D}/sites.csv")
ath   = pd.read_csv(f"{D}/athletes.csv")
print(sites.to_string())                                   # altitudes de tous les sites

# garder seulement les blocs suivis d'un tir (retire la dernière ligne droite)
n0 = len(ap)
ap = ap.merge(shots, on=["race_id","athlete_id","bout"], how="inner")
ap = (ap.merge(races[["race_id","format","site","station_glide_index"]], on="race_id")
        .merge(sites[["site","stadium_altitude_m"]], on="site")
        .merge(ath[["athlete_id","hr_max_test_bpm","residence_altitude_m"]], on="athlete_id"))
ap["rb"] = ap.race_id + "_" + ap.bout.astype(str)
ap = ap.dropna(subset=["hr_end10","hr_start","v_last60","v_last120","v_mean"]).reset_index(drop=True)
print("blocs:", n0, "->", len(ap))
print(ap.groupby(["format","bout"]).size().unstack())

# 1) quelle part de variance est du terrain/conditions (commune au peloton) ?
for c in ["v_last60","v_mean","hr_end10"]:
    r  = ap[c] - ap.groupby("rb")[c].transform("mean")
    r2 = r - r.groupby(ap.athlete_id).transform("mean")
    print(f"{c:10s} SD totale {ap[c].std():.2f} | sans (course,passage) {r.std():.2f} | + sans athlète {r2.std():.2f}")

# 2) FC d'arrivée ~ vitesse de la fin de boucle, effets fixes (course,passage) et athlète
cl = dict(cov_type="cluster", cov_kwds={"groups": ap.race_id.factorize()[0]})
specs = {
  "A (v_last60)":            ("v_last60",  60,  "hr_end10 ~ v_last60 + C(rb) + C(athlete_id)"),
  "B (+v_mean, hr_start)":   ("v_last60",  60,  "hr_end10 ~ v_last60 + v_mean + hr_start + C(rb) + C(athlete_id)"),
  "C (v_last120)":           ("v_last120", 120, "hr_end10 ~ v_last120 + v_mean + hr_start + C(rb) + C(athlete_id)"),
}
for k, (col, win, f) in specs.items():
    m = smf.ols(f, ap).fit(**cl)
    t = m.summary2().tables[1]
    print("\n", k, "| R2", round(m.rsquared, 3), "| n", int(m.nobs))
    print(t[~t.index.str.contains(r"^C\(")].round(3))
    b = m.params[col]
    if b > 0:   # bpm par m/s -> secondes perdues par bpm économisé (ordre de grandeur)
        print(f"  coût ≈ {win/ap[col].mean()/b:.2f} s de ski par bpm économisé")
    else:
        print("  pente <= 0 : pas de lien exploitable")

# 3) vérif pénalités (appariement réel)
res = pd.read_csv(f"{D}/results.csv")
mc = [c for c in res.columns if c.startswith("misses_bout")]
print("fautes totales (sprint/poursuite/mass):",
      res.merge(races[["race_id","format"]], on="race_id").query("format!='individual'")[mc].sum().sum())