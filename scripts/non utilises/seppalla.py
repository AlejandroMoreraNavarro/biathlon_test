# scripts/coach_seppala.py  (non exécuté) ; nécessite simlib.py et loops2.parquet
import numpy as np, pandas as pd
import simlib as S

A2 = "ATH883"
S.iak = S.ids.index(A2); i = S.iak
S.HRMAX = float(S.ath.set_index("athlete_id").loc[A2, "hr_max_test_bpm"])
P = S.fit([r for v in S.RACES_BY_FMT.values() for r in v])

# ---- plages observées pour ce coureur ----
dd = S.d[S.d.athlete_id == A2]
L = pd.read_parquet("loops2.parquet"); l2 = L[L.athlete_id == A2]
print(f"{A2}: {S.f[S.f.athlete_id == A2].race_id.nunique()} courses finies | {len(dd)} tirs avec FC | {len(l2)} boucles")
print("hr_rel 5/50/95 % (bpm):", (dd.hr_rel.quantile([.05, .5, .95]) * S.HRMAX).round(1).tolist())
print("setup_c 5/50/95 % (s):", dd.setup_c.quantile([.05, .5, .95]).round(1).tolist())
sd_i = (l2.lw0 - l2.lw0.mean()).std()
print(f"SD intra de lw0 : {sd_i*100:.2f} % (Åkerman 6,29 %, n boucles ici = {len(l2)})")
for fmt in S.FM:
    print(f"ski {fmt:10s} niveau {P['SKI'][fmt]['a'][i]*100:+.2f} % (SE {P['SKI'][fmt]['se'][i]*100:.2f} %)")
print("A_SH (adresse) :", round(P["A_SH"][i], 2), "| pente vent :", round(P["BW_SH"][i], 2))

S.CAP_V = 2 * sd_i          # même convention : 2 SD intra du coureur
SIM = ("individual", "sprint", "pursuit")   # courses qui comptent pour la qualification

def pq(**kw):
    r = S.simulate(P, 20000, seed=1, **kw); h = r["q"][:, i]
    return h.mean(), np.sqrt(h.mean() * (1 - h.mean()) / len(h)), r["P"][0][:, i].mean() + r["P"][1][:, i].mean() + r["P"][2][:, i].mean()

p0, se0, s0 = pq()
print(f"\nBase : P(qualifié) {p0:.3f} ± {se0:.3f} | points d'étape moyens {s0:.1f}")
print("Vent :", {lab: round(pq(wind_shift=w)[0], 3) for lab, w in [("-1,5", -1.5), ("+3", 3)]})

print("\nGrille effort (+k bpm) x setup (s) sur R37-R39 : P(qualifié) ; plafond =", round(S.CAP_V, 3))
for bv in (18.5, 24.9, 31.2):
    S.B_LW0 = bv
    print(f"\nb = {bv} (limite {S.CAP_V*bv:.1f} bpm)")
    for lev_name, lev in [("sprint+pours.", ("sprint", "pursuit")), ("3 courses", SIM)]:
        for k in (0, 1, 2, 3):
            row = []
            for s in (0, -1, -2, -3):
                kw = dict(dhr=-k, lever=lev if k else (), dset=s, lever_s=lev if s else ())
                row.append(f"{pq(**kw)[0]:.3f}")
            print(f"  {lev_name:14s} +{k} bpm : " + " | ".join(row) + "   (setup 0, -1, -2, -3 s)")
S.B_LW0 = 24.9

print("\nSetup seul, par course (dset=-3) :")
for fmt in SIM:
    print(f"  {fmt:10s} {pq(dset=-3, lever_s=(fmt,))[0]:.3f}")