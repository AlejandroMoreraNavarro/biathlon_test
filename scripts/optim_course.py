"""optim_course.py : optimisation de l'allure et du temps d'installation au tir (Åkerman, semaine finale).

Pour chaque format et spécification FC (A, B), recherche exhaustive sur une grille
  x  = gains de log-vitesse sur (60 dernières s, 60-120 s, reste de la boucle),
  ds = variation du temps d'installation par passage (s),
qui minimise le temps attendu (modele_course.course_time) sous la contrainte
FC moyenne de ski <= plafond empirique P95. Puis sensibilité à l'amplitude max de x.

Usage (depuis n'importe où) : python scripts/optim_course.py
Sorties : optim_course_results.csv, optim_course_sensitivity.csv (à la racine du dépôt).
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import modele_course as MC

ROOT = Path(__file__).resolve().parents[1]
OUT_MAIN = ROOT / "optim_course_results.csv"
OUT_SENS = ROOT / "optim_course_sensitivity.csv"

ATHLETE = MC.AK
FORMATS = ["individual", "sprint", "pursuit", "mass_start"]
SPECS = ["A", "B"]
WIND = MC.WIND_FINAL

DS_VALUES = np.arange(-3.0, 3.01, 1.0)      # variation du setup (s par passage)
X_MIN, X_MAX_MAIN, X_STEP = -0.02, 0.02, 0.01   # grille d'allure (log-vitesse)
X_MAX_SENSITIVITY = [0.01, 0.02, 0.03]

SUMMARY_COLS = ["format", "spec", "delta_time", "delta_faults", "x0", "x1", "x2", "ds",
                "hr_mean_pred", "hr_limit", "n_admissible", "n_rejected"]


def make_x_values(x_max):
    return np.round(np.arange(X_MIN, x_max + X_STEP / 2, X_STEP), 4)


def evaluate(M, fmt, spec, x, ds):
    return MC.course_time(M, ATHLETE, fmt, WIND[fmt], x=tuple(x), ds=float(ds), spec=spec)


def optimize(M, fmt, spec, x_max):
    """Recherche exhaustive ; seules les stratégies sous le plafond P95 de FC comptent pour l'optimum.
    Renvoie (référence, meilleur ou None, comptes)."""
    base = evaluate(M, fmt, spec, (0.0, 0.0, 0.0), 0.0)
    best, n_eval, n_ok = None, 0, 0
    for x in itertools.product(make_x_values(x_max), repeat=3):
        for ds in DS_VALUES:
            result = evaluate(M, fmt, spec, x, ds)
            n_eval += 1
            if not result["hr_ski_ok"]:
                continue
            n_ok += 1
            if best is None or result["time"] < best["result"]["time"]:
                best = {"x": tuple(float(v) for v in x), "ds": float(ds), "result": result}
    stats = {"evaluated": n_eval, "admissible": n_ok, "rejected": n_eval - n_ok}
    return base, best, stats


def hr_increase(M, spec, x):
    """Variation de FC estimée au pas de tir, en bpm."""
    b = M["hr"][spec]
    return b["l0"] * x[0] + b["l1"] * x[1] + b["l2"] * x[2]


def make_row(M, fmt, spec, x_max, base, best, stats):
    """Ligne de résultats (NaN si aucune stratégie admissible)."""
    row = {"format": fmt, "spec": spec, "x_max": x_max,
           "time_base": base["time"], "faults_base": base["fautes"],
           "n_evaluated": stats["evaluated"], "n_admissible": stats["admissible"],
           "n_rejected": stats["rejected"]}
    if best is None:
        row.update(time_opt=np.nan, delta_time=np.nan, faults_opt=np.nan, delta_faults=np.nan,
                   x0=np.nan, x1=np.nan, x2=np.nan, ds=np.nan, dhr=np.nan, hr_mean_pred=np.nan,
                   hr_limit=base["hr_ski_limit_pct"] * 100)
        return row
    r, x = best["result"], best["x"]
    row.update(time_opt=r["time"], delta_time=r["time"] - base["time"],
               faults_opt=r["fautes"], delta_faults=r["fautes"] - base["fautes"],
               x0=x[0], x1=x[1], x2=x[2], ds=best["ds"], dhr=hr_increase(M, spec, x),
               hr_mean_pred=r["hr_ski_mean_pct"] * 100, hr_limit=r["hr_ski_limit_pct"] * 100)
    return row


def print_result(M, fmt, spec, base, best, x_max, stats):
    print(f"\n{fmt.upper()} | spécification {spec} | x_max={x_max:.2f}")
    print("-" * 75)
    print(f"Référence : {base['time']:.1f} s (ski {base['ski']:.1f}, pas de tir {base['range']:.1f}, "
          f"pénalités {base['pen']:.1f})")
    print(f"FC moyenne de référence : {base['hr_ski_mean_pct'] * 100:.2f} % FCmax")
    print(f"Plafond P95 : {base['hr_ski_limit_pct'] * 100:.2f} % FCmax")
    print(f"\nStratégies : {stats['evaluated']} évaluées | {stats['admissible']} admissibles | "
          f"{stats['rejected']} rejetées")

    if best is None:
        print("\nAUCUNE STRATÉGIE ADMISSIBLE.")
        print("Le plafond de FC exclut toutes les combinaisons explorées.")
        if not base["hr_ski_ok"]:
            print("ATTENTION : même la stratégie de référence dépasse le plafond.")
        return

    x, ds, r = best["x"], best["ds"], best["result"]
    setup0 = M["tir"]["mu"]["setup_s"][ATHLETE]
    print(f"\nOptimum admissible : {r['time']:.1f} s (ski {r['ski']:.1f}, pas de tir {r['range']:.1f}, "
          f"pénalités {r['pen']:.1f})")
    print(f"Gain de temps attendu : {r['time'] - base['time']:+.1f} s")
    print(f"Variation des fautes attendues : {r['fautes'] - base['fautes']:+.3f}")
    print("\nContrainte de FC :")
    print(f"  FC moyenne prédite : {r['hr_ski_mean_pct'] * 100:.2f} % FCmax")
    print(f"  Plafond P95 : {r['hr_ski_limit_pct'] * 100:.2f} % FCmax")
    print(f"  Marge : {(r['hr_ski_limit_pct'] - r['hr_ski_mean_pct']) * 100:+.2f} points")
    print("\nStratégie :")
    for i, name in enumerate(["x0", "x1", "x2"]):
        print(f"  {name} = {x[i]:+.3f} ({100 * (np.exp(x[i]) - 1):+.2f} % de vitesse)")
    print(f"  Variation FC estimée au tir : {hr_increase(M, spec, x):+.2f} bpm")
    print(f"  Setup : {setup0:.1f} -> {setup0 + ds:.1f} s ({ds:+.1f} s/passage)")

    at_x_edge = any(abs(v - X_MIN) < 1e-8 or abs(v - x_max) < 1e-8 for v in x)
    at_ds_edge = abs(ds - DS_VALUES.min()) < 1e-8 or abs(ds - DS_VALUES.max()) < 1e-8
    if at_x_edge or at_ds_edge:
        print("ATTENTION : optimum sur une frontière de la grille.")


def check_setup_range():
    """Plage P1-P99 du setup observé pour l'athlète (pour détecter une extrapolation)."""
    d = MC.MT.load_data()
    a = d[d.athlete_id == ATHLETE]
    if a.empty:
        print("ATTENTION : aucune donnée de tir disponible pour", ATHLETE)
        return None
    q = a.setup_s.quantile([0.01, 0.50, 0.99])
    print("\nPlage de setup observée pour Alvar :")
    print(f"  P1={q.loc[0.01]:.1f} s | médiane={q.loc[0.50]:.1f} s | P99={q.loc[0.99]:.1f} s")
    return float(q.loc[0.01]), float(q.loc[0.99])


def main():
    print("=== OPTIMISATION ALLURE / SETUP ===")
    print("Athlète :", ATHLETE)
    print("Vents :", WIND)
    print("Grille x :", X_MIN, "à", X_MAX_MAIN, "par pas de", X_STEP)
    print("Grille setup :", DS_VALUES.tolist())
    print("Contrainte : FC moyenne ski <= plafond empirique P95")

    M = MC.build(verbose=True)
    setup_range = check_setup_range()

    # ---- optimisation principale ----
    print("\n\n========== OPTIMISATION PRINCIPALE ==========")
    rows = []
    for fmt in FORMATS:
        for spec in SPECS:
            base, best, stats = optimize(M, fmt, spec, X_MAX_MAIN)
            print_result(M, fmt, spec, base, best, X_MAX_MAIN, stats)
            rows.append(make_row(M, fmt, spec, X_MAX_MAIN, base, best, stats))
            if best is not None and setup_range is not None:
                setup = M["tir"]["mu"]["setup_s"][ATHLETE] + best["ds"]
                lo, hi = setup_range
                if setup < lo or setup > hi:
                    print(f"ATTENTION : setup optimisé ({setup:.1f} s) hors de la plage P1-P99 [{lo:.1f}, {hi:.1f}].")
    results = pd.DataFrame(rows)
    results.to_csv(OUT_MAIN, index=False)
    print("\n\n========== SYNTHÈSE PRINCIPALE ==========")
    print(results[SUMMARY_COLS].round(3).to_string(index=False))
    print(f"\nRésultats sauvegardés dans {OUT_MAIN.name}")

    # ---- sensibilité à l'amplitude maximale de l'allure ----
    print("\n\n========== SENSIBILITÉ AU PLAFOND D'ALLURE ==========")
    rows = []
    for x_max in X_MAX_SENSITIVITY:
        for fmt in FORMATS:
            for spec in SPECS:
                base, best, stats = optimize(M, fmt, spec, x_max)
                rows.append(make_row(M, fmt, spec, x_max, base, best, stats))
    sensitivity = pd.DataFrame(rows)
    sensitivity.to_csv(OUT_SENS, index=False)
    print(sensitivity[["x_max"] + SUMMARY_COLS].round(3).to_string(index=False))
    print(f"\nSensibilité sauvegardée dans {OUT_SENS.name}")


if __name__ == "__main__":
    main()