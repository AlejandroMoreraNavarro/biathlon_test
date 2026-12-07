# scripts/predictions.py  (non exécuté)
import numpy as np, pandas as pd
import simlib as S

P0 = S.fit([r for v in S.RACES_BY_FMT.values() for r in v])
nm = S.ath.set_index("athlete_id").name
o = S.simulate(P0, 20000, seed=1)
fr = o["frank"]
tab = pd.DataFrame({
    "athlete_id": S.ids, "name": [nm[a] for a in S.ids], "pts_avant": S.pts0,
    **{f"pts_{r}": o["P"][k].mean(0) for k, r in enumerate(["R37", "R38", "R39", "R40"])},
    "pts_finaux": o["tot"].mean(0), "rang_moy": fr.mean(0) + 1,
    "rang_p5": np.percentile(fr, 5, axis=0) + 1, "rang_p95": np.percentile(fr, 95, axis=0) + 1,
    "P_top10": (fr < 10).mean(0), "P_top3": (fr < 3).mean(0), "P_mass_start": o["q"].mean(0)})
tab.round(3).to_csv("predictions_semaine_finale.csv", index=False)
print(tab.round(2).head(15).to_string(index=False))

ib, ia, isp = (S.ids.index(x) for x in ("ATH782", "ATH426", "ATH883"))
print("\nObjectifs selon le vent : P(Boyko top 3) | P(Åkerman top 10) | P(Seppälä qualifié mass start)")
for lab, kw in {"prévision": {}, "vent -1,5 m/s": dict(wind_shift=-1.5), "vent +3 m/s": dict(wind_shift=3)}.items():
    r = S.simulate(P0, 20000, seed=1, **kw)
    print(f"  {lab:14s} {(r['frank'][:, ib] < 3).mean():.3f} | {(r['frank'][:, ia] < 10).mean():.3f} | {r['q'][:, isp].mean():.3f}")