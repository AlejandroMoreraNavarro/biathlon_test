# scripts/simulateur.py  (NON exécuté) -- python scripts/simulateur.py [B_BOOT]
import copy
import numpy as np, pandas as pd
import simlib as SL
from simlib import *          # lecture seule ; ne JAMAIS affecter B_LW0 / CAP_V ici (utiliser SL.)
import modele_tir as MT

NS = ["Individuelle R37", "Sprint R38", "Poursuite R39", "Mass Start R40"]
SPM = ("sprint", "pursuit", "mass_start")
all_rids = [r for v in RACES_BY_FMT.values() for r in v]

# ---------- ajustement complet + contrôle ----------
P0 = fit(all_rids, verbose=True)

hist = res.merge(races[["race_id", "format"]], on="race_id")
H = hist.groupby(["athlete_id", "format"]).points.sum().div(9).unstack().fillna(0)
WH = races.groupby("format").station_wind_ms.mean()
WIND_H = {"R37": WH["individual"], "R38": WH["sprint"], "R39": WH["pursuit"], "R40": WH["mass_start"]}
o = simulate(P0, S_MAIN, wind=WIND_H)
print("\nContrôle (vents historiques moyens), Åkerman points/course : sim (SD) | hist (SE hist ~ 8)")
for name, p in zip(FM, o["P"]):
    print(f"  {name:10s} {p[:, iak].mean():5.1f} ({p[:, iak].std():4.1f}) | {H.loc[AK, name]:5.1f}")

# ---------- scénario haut : niveau de ski d'Åkerman non shrinké ----------
P1 = copy.deepcopy(P0)
for fmt in FM:
    g = f[f.format == fmt]; P1["SKI"][fmt]["a"][iak] = g[g.athlete_id == AK].rel.mean()

# ---------- scénarios ----------
print("\nScénario | P(top10) ± SE Monte-Carlo | points finaux moyens")
W16 = {"R37": 1.6, "R38": 1.9, "R39": 2.2, "R40": 1.3}
sc = [("base (vent prévu)", {}),
      ("individuelle à 1,6 m/s", dict(wind=W16)),
      ("vent +3 m/s", dict(wind_shift=3)),
      ("vent -1,5 m/s", dict(wind_shift=-1.5)),
      ("FC -3 bpm, individuelle, effet 100 %", dict(dhr=3, eff=1, lever=("individual",))),
      ("FC -3 bpm, individuelle, effet 50 %", dict(dhr=3, eff=.5, lever=("individual",))),
      ("FC -3 bpm, 4 formats, effet 100 %", dict(dhr=3, eff=1, lever=tuple(LAY))),
      ("FC -3 bpm, 4 formats, effet 50 %", dict(dhr=3, eff=.5, lever=tuple(LAY)))]
for name, kw in sc:
    r = simulate(P0, S_MAIN, **kw); h = r["frank"][:, iak] < 10
    print(f"{name:40s} {h.mean():.3f} ± {np.sqrt(h.mean()*(1-h.mean())/len(h)):.3f} | {r['tot'][:, iak].mean():.0f}")

# ---------- optimisation : temps de setup par format (mêmes tirages pour tous) ----------
print("\nGrille setup (s par passage, vs habituel) | P(top10) | points finaux  [SE MC ~0.003]")
for fmt in FM:
    for ds_ in [-3, -2, -1, 0, 1, 2, 3, 5]:
        r = simulate(P0, 10000, seed=1, dset=ds_, lever_s=(fmt,))
        h = r["frank"][:, iak] < 10
        print(f"  {fmt:10s} {ds_:+3d} s | {h.mean():.3f} | {r['tot'][:, iak].mean():.1f}")

# ---------- comparaison détaillée : état actuel vs stratégie (tirages communs) ----------
def compare_detail(name, kw, Pm=None, S=20000):
    Pm = Pm or P0
    b = simulate(Pm, S, seed=1); m = simulate(Pm, S, seed=1, **kw)
    hb, hm = b["frank"][:, iak] < 10, m["frank"][:, iak] < 10
    print(f"\n=== {name} ===")
    print(f"{'course':18s}{'temps base':>11s}{'Δtemps':>9s}{'fautes':>8s}{'Δfautes':>9s}{'rang':>7s}{'Δrang':>7s}{'pts':>6s}{'Δpts':>7s}")
    for k, n in enumerate(NS):
        pb, pm = b["P"][k][:, iak], m["P"][k][:, iak]
        print(f"{n:18s}{b['TI'][:, k].mean():11.0f}{(m['TI'][:, k] - b['TI'][:, k]).mean():+9.1f}"
              f"{b['MI'][:, k].mean():8.2f}{(m['MI'][:, k] - b['MI'][:, k]).mean():+9.2f}"
              f"{b['RK'][:, k].mean():7.1f}{(m['RK'][:, k] - b['RK'][:, k]).mean():+7.1f}"
              f"{pb.mean():6.1f}{(pm - pb).mean():+7.2f}")
    db = m["tot"][:, iak] - b["tot"][:, iak]
    print(f"Total semaine : {b['tot'][:, iak].mean():.0f} -> {m['tot'][:, iak].mean():.0f} pts "
          f"(Δ {db.mean():+.1f}) | rang général moyen {b['frank'][:, iak].mean()+1:.1f} -> "
          f"{m['frank'][:, iak].mean()+1:.1f} | P(top10) {hb.mean():.3f} -> {hm.mean():.3f}")

print("\n(Δ négatif en temps ou en rang = amélioration)")
for lbl, Pm in [("BASE", P0), ("SKI BRUT", P1)]:
    print(f"\n########## {lbl} ##########")
    compare_detail("Allure +3 bpm + setup -2 s (S, P, M)",
                   dict(dhr=-3, lever=SPM, dset=-2, lever_s=SPM), Pm)

# ---------- grille : allure (+k bpm) x setup (s) ----------
dc = MT.apply_centering(d, MT.centering(d))
print("\nPlage observée de hr_c d'Åkerman (bpm équivalents), quantiles 5/50/95 % :",
      (dc[dc.athlete_id == AK].hr_c.quantile([.05, .5, .95]) * HRMAX).round(1).tolist())

def grid(Pm, label, bv, S=10000):
    SL.B_LW0 = bv
    b = simulate(Pm, S, seed=1); hb = (b["frank"][:, iak] < 10).mean()
    print(f"\nGrille {label}, b={bv} (limite {SL.CAP_V*bv:.1f} bpm) : P(top10) [Δpts]   (base {hb:.3f}) ; * = plafonné")
    sets = [0, -1, -2, -3]
    print(f"{'allure':>16s}" + "".join(f"{'setup '+str(s)+' s':>18s}" for s in sets))
    for k in [0, 1, 2, 3, 4, 5]:
        row = f"{'+'+str(k)+' bpm ('+format(k/bv*100,'.0f')+'%)'+('*' if k > SL.CAP_V*bv else ''):>16s}"
        for s in sets:
            if k == 0 and s == 0:
                row += f"{hb:12.3f} [  0.0]"; continue
            kw = dict(dhr=-k, lever=SPM if k else (), dset=s, lever_s=SPM if s else ())
            r = simulate(Pm, S, seed=1, **kw)
            row += f"{(r['frank'][:, iak] < 10).mean():12.3f} [{(r['tot'][:, iak] - b['tot'][:, iak]).mean():+5.1f}]"
        print(row)

for bv in (31.2, 18.5):
    grid(P0, "BASE", bv)
SL.B_LW0 = 0.5 * (SL.B_A[0] + SL.B_B[0])

# ---------- DIAG G : individuelle, Åkerman selon le vent (bruit de vent coupé) ----------
def exp_faults(P, fmt, w):
    e = np.zeros(N)
    for b, st in enumerate(LAY[fmt]):
        e += 5 / (1 + np.exp(P["A"] + P["FMT"][fmt] + P["bpos"] * st + P["bb"] * (b + 1) + P["bw"] * w))
    return e

print("\nDIAG G : individuelle, selon le vent")
for w in [1.3, 2.3, 3.0, 4.6]:
    e = exp_faults(P0, "individual", w)
    r = simulate(P0, 10000, seed=1, wind={"R37": w, "R38": 1.9, "R39": 2.2, "R40": 1.3}, wind_sd=0.0)
    print(f"  vent {w}: fautes Åkerman {e[iak]:.2f} | peloton {e.mean():.2f} | "
          f"rang simulé moyen {r['RK'][:, 0].mean():.1f} | pts {r['P'][0][:, iak].mean():.1f}")
a = f[(f.athlete_id == AK) & (f.format == "individual")]
print(f"  observé : fautes moy {a.misses_total.mean():.2f} | points médiane {a.points.median():.0f}, "
      f"moyenne {a.points.mean():.1f}")

# ---------- scénario haut : ski brut ----------
o1 = simulate(P1, 10000, wind=WIND_H)
print("\nScénario haut (ski brut), vents historiques : sim | hist")
for name, p in zip(FM, o1["P"]):
    print(f"  {name:10s} {p[:, iak].mean():5.1f} | {H.loc[AK, name]:5.1f}")
r1 = simulate(P1, 10000); h1 = r1["frank"][:, iak] < 10
print(f"P(top10) vent prévu, ski brut : {h1.mean():.3f} | points finaux {r1['tot'][:, iak].mean():.0f}")

# ---------- robustesse : pente b (COST), plafond, bootstrap des paramètres ----------
STRAT = dict(dhr=-3, lever=SPM, dset=-2, lever_s=SPM)
B0, CAP0 = SL.B_LW0, SL.CAP_V

print("\nSensibilité à b : P(top10) avant -> après | Δpts")
for lab, bv in [("spec B", 18.5), ("milieu A/B", 24.9), ("spec A", 31.2), ("ancien COST x0,5", 57.2)]:
    for cap in (CAP0, np.inf):
        SL.B_LW0, SL.CAP_V = bv, cap
        b = simulate(P0, 20000, seed=1); m = simulate(P0, 20000, seed=1, **STRAT)
        print(f"  b={bv:5.1f} {lab:16s} COST≈{60/bv:.2f} s/bpm | plafond {'oui' if np.isfinite(cap) else 'non'} "
              f"(limite {cap*bv:.1f} bpm): {(b['frank'][:, iak] < 10).mean():.3f} -> "
              f"{(m['frank'][:, iak] < 10).mean():.3f} | {(m['tot'][:, iak] - b['tot'][:, iak]).mean():+.1f}")
SL.B_LW0, SL.CAP_V = B0, CAP0

if B_BOOT > 0:
    rngb = np.random.default_rng(321); rb = np.random.default_rng(7); R = []
    for b_ in range(B_BOOT):
        rids = []
        for fmt, rl in RACES_BY_FMT.items():
            rids += list(rngb.choice(rl, len(rl), replace=True))
        try:
            Pb = fit(rids)
        except Exception:
            continue
        bs, se = (B_A, B_B)[rb.integers(2)]
        SL.B_LW0 = max(rb.normal(bs, se), 5.0)        # plancher 5 : inventé, évite COST explosif
        s0 = simulate(Pb, 4000, seed=b_); s1 = simulate(Pb, 4000, seed=b_, **STRAT)
        R.append(((s0["frank"][:, iak] < 10).mean(), (s1["frank"][:, iak] < 10).mean(),
                  (s1["tot"][:, iak] - s0["tot"][:, iak]).mean(), Pb["bhr"], Pb["bset"], SL.B_LW0))
    SL.B_LW0 = B0
    R = np.array(R)
    q = lambda x: f"moy {x.mean():.3f} | 5-95 % [{np.percentile(x, 5):.3f} ; {np.percentile(x, 95):.3f}]"
    print(f"\nBootstrap paramètres + b ({len(R)} réussis), stratégie +3 bpm / -2 s, plafond actif")
    print("  P(top10) avant :", q(R[:, 0])); print("  P(top10) après :", q(R[:, 1]))
    print("  Δpts           :", q(R[:, 2]), f"| part Δ>0 : {(R[:, 2] > 0).mean():.2f}")
    print("  coef hr_c      :", q(R[:, 3])); print("  coef setup_c   :", q(R[:, 4])); print("  b tiré         :", q(R[:, 5]))