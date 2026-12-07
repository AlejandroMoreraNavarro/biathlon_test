"""rapport_strategie.py : traduit les résultats d'optim_course.py en phrases lisibles.

Pour chaque course de la semaine finale (R37 à R40) :
  1. ce que rapporte une accélération (temps, FC, proba de toucher, fautes) ;
  2. si prendre plus de temps au pas de tir compense (ou si en gagner coûte trop de fautes) ;
  3. la stratégie optimale de la grille, avec la fourchette spécification A / B.

Aucun nouvel ajustement : tout vient de modele_course.build() et de optim_course.optimize / evaluate.
Tous les chiffres sont des PREDICTIONS du modèle (observationnelles, non causales).

Usage : python scripts/rapport_strategie.py
Sortie : console + rapport_strategie.txt (racine du dépôt).
"""
from pathlib import Path

import numpy as np

import modele_course as MC
import optim_course as OC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "rapport_strategie.txt"
RACES = {"individual": "R37 Individuelle", "sprint": "R38 Sprint",
         "pursuit": "R39 Poursuite", "mass_start": "R40 Mass start"}
UNIFORM_STEPS = [0.01, 0.02, 0.03]      # allure identique sur les 3 fenêtres, setup inchangé
X0 = (0.0, 0.0, 0.0)

lines = []


def out(s=""):
    lines.append(s)
    print(s)


def f(v, d=1, sign=False):
    """Nombre au format français (virgule), avec signe optionnel."""
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",")


def speed_pct(x):
    return 100 * (np.exp(x) - 1)


def p_mean(r):
    """P(toucher) par balle, moyenne sur les passages de la course (en %)."""
    return 100 * float(np.mean(r["p"]))


def setup_bilan(base, r, ds, setup0):
    """Décrit l'effet d'un changement de setup seul (allure inchangée)."""
    d_range, d_pen = r["range"] - base["range"], r["pen"] - base["pen"]
    d_time = r["time"] - base["time"]
    out(f"   pas de tir {f(d_range, 1, True)} s ; P(toucher) par balle {f(p_mean(base))} % -> {f(p_mean(r))} % ; "
        f"fautes attendues {f(r['fautes'] - base['fautes'], 2, True)} (pénalités {f(d_pen, 1, True)} s)")
    return d_time, r["fautes"] - base["fautes"]


def report_format(M, fmt, setup_rng):
    base = OC.evaluate(M, fmt, "A", X0, 0.0)       # sans effet de la spec (x = 0)
    setup0 = M["tir"]["mu"]["setup_s"][OC.ATHLETE]
    ds_hi, ds_lo = float(OC.DS_VALUES.max()), float(OC.DS_VALUES.min())
    out("\n" + "=" * 78)
    out(f"{RACES[fmt]} (vent prévu {f(OC.WIND[fmt])} m/s, {f(MC.DIST_FINAL[fmt])} km)")
    out("=" * 78)
    out(f"Référence (allure et setup habituels d'Åkerman) : {f(base['time'], 0)} s, "
        f"{f(base['fautes'], 2)} fautes attendues, P(toucher) par balle {f(p_mean(base))} %.")

    # ---- 1. accélérer ----
    out("\n1) ACCÉLÉRER")
    results = {}
    for spec in OC.SPECS:
        _, best, _ = OC.optimize(M, fmt, spec, OC.X_MAX_MAIN)
        results[spec] = best
        if best is None:
            out(f"   Spec {spec} : aucune stratégie admissible sous le plafond de FC.")
            continue
        x = best["x"]
        ra = OC.evaluate(M, fmt, spec, x, 0.0)
        out(f"   Spec {spec} : accélérer de {f(speed_pct(x[0]), 1, True)} % sur toutes les boucles "
            f"fait gagner {f(base['ski'] - ra['ski'])} s de ski ; effet net sur le temps total, tir compris : "
            f"{f(ra['time'] - base['time'], 1, True)} s.")
        out(f"      Coût : FC en fin de boucle {f(OC.hr_increase(M, spec, x), 1, True)} bpm ; FC moyenne de ski prédite "
            f"{f(ra['hr_ski_mean_pct'] * 100)} % FCmax pour un plafond P95 de {f(ra['hr_ski_limit_pct'] * 100)} %.")
        out(f"      Tir : P(toucher) par balle {f(p_mean(base))} % -> {f(p_mean(ra))} % ; "
            f"fautes attendues {f(ra['fautes'] - base['fautes'], 2, True)}.")
    out("   Valeur d'un point d'allure en plus (setup inchangé) :")
    for v in UNIFORM_STEPS:
        parts = []
        for spec in OC.SPECS:
            r = OC.evaluate(M, fmt, spec, (v, v, v), 0.0)
            parts.append(f"{f(r['time'] - base['time'], 1, True)} s (spec {spec}, plafond FC "
                         f"{'respecté' if r['hr_ski_ok'] else 'DÉPASSÉ'})")
        out(f"      +{f(speed_pct(v))} % : " + " | ".join(parts))

    # ---- 2. setup ----
    out(f"\n2) PRENDRE DU TEMPS AU TIR (setup habituel {f(setup0)} s ; allure inchangée)")
    r_hi = OC.evaluate(M, fmt, "A", X0, ds_hi)
    print_hi = f"   +{f(ds_hi, 0)} s par passage (setup {f(setup0 + ds_hi)} s) :"
    out(print_hi)
    d, df = setup_bilan(base, r_hi, ds_hi, setup0)
    out(f"   bilan {f(d, 1, True)} s -> "
        f"{'COMPENSE : le temps pris est plus que rattrapé par les fautes évitées' if d < 0 else 'NE COMPENSE PAS : le temps pris coûte plus que les fautes évitées ne rapportent'}.")
    r_lo = OC.evaluate(M, fmt, "A", X0, ds_lo)
    out(f"   Gagner du temps au tir ({f(ds_lo, 0)} s par passage, setup {f(setup0 + ds_lo)} s) :")
    d, df = setup_bilan(base, r_lo, ds_lo, setup0)
    if d < 0:
        verdict = "RENTABLE net" + (" malgré les fautes en plus" if df > 0 else " (sans fautes en plus)")
    else:
        verdict = "NON RENTABLE : les fautes en plus coûtent plus que le temps gagné"
    out(f"   bilan {f(d, 1, True)} s -> {verdict}.")

    # ---- 3. optimum de la grille ----
    out("\n3) STRATÉGIE OPTIMALE DE LA GRILLE (allure + setup, sous plafond de FC)")
    for spec in OC.SPECS:
        best = results[spec]
        if best is None:
            continue
        x, ds, r = best["x"], best["ds"], best["result"]
        allure_seule = OC.evaluate(M, fmt, spec, x, 0.0)["time"] - base["time"]
        total = r["time"] - base["time"]
        out(f"   Spec {spec} : allure {f(speed_pct(x[0]), 1, True)} %, setup {f(ds, 0, True)} s/passage -> "
            f"{f(total, 1, True)} s au total, dont allure ≈ {f(allure_seule, 1, True)} s et setup ≈ "
            f"{f(total - allure_seule, 1, True)} s ; fautes {f(r['fautes'] - base['fautes'], 2, True)}.")
        lo, hi = setup_rng
        setup = setup0 + ds
        if setup < lo or setup > hi:
            out(f"      ATTENTION : setup {f(setup)} s hors de la plage observée [{f(lo)} ; {f(hi)}] s.")
        if any(abs(v - OC.X_MIN) < 1e-8 or abs(v - OC.X_MAX_MAIN) < 1e-8 for v in x) \
                or abs(ds - ds_lo) < 1e-8 or abs(ds - ds_hi) < 1e-8:
            out("      ATTENTION : optimum sur une frontière de la grille -> à lire comme une tendance, pas comme un optimum.")


def main():
    M = MC.build(verbose=False)
    d = MC.MT.load_data()
    q = d[d.athlete_id == OC.ATHLETE].setup_s.quantile([0.01, 0.99])
    setup_rng = (float(q.loc[0.01]), float(q.loc[0.99]))
    out(f"RAPPORT STRATÉGIE : {OC.ATHLETE}, semaine finale (d'après notre modèle)")
    out(f"Plage de setup observée pour l'athlète (P1-P99) : {f(setup_rng[0])} à {f(setup_rng[1])} s.")
    for fmt in OC.FORMATS:
        report_format(M, fmt, setup_rng)
    out("\n" + "-" * 78)
    out("Lecture : prédictions du modèle, associations observées et non effets causaux prouvés ; gains en "
        "secondes, non convertis en rang ni en points ; incertitude non chiffrée (A / B = simple fourchette).")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nRapport sauvegardé dans {OUT.name}")


if __name__ == "__main__":
    main()