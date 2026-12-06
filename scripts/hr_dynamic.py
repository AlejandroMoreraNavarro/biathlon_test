"""hr_dynamic.py : dynamique FC ~ vitesse sur les boucles de ski.

Lit les séries 1 Hz (candidate/data/timeseries/R*.parquet), découpe chaque
boucle de ski en 4 fenêtres (3 x 60 s avant le pas de tir + le reste de la
boucle), calcule la vitesse relative par fenêtre et les FC de début / fin de
boucle, écrit loops2.parquet, puis estime la pente vitesse -> FC (specs A et B).

Usage (depuis n'importe où) :
    python scripts/hr_dynamic.py [--data candidate/data] [--out loops2.parquet]

Déterministe : aucune graine aléatoire.
"""
import argparse
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean sur fenêtres vides

ROOT = Path(__file__).resolve().parents[1]
ATHLETE = "ATH426"          # Åkerman
WIN = 60                    # s, largeur des 3 fenêtres avant le pas de tir
MIN_LOOP_S = 4 * WIN        # boucle trop courte -> écartée (3 fenêtres + >= 60 s de reste)
MIN_FINITE = 0.7            # part minimale de vitesses GPS valides par fenêtre
HR_RANGE = (30, 220)        # bpm plausibles, le reste -> NaN
WINDOWS = ["lw0", "lw1", "lw2", "lw3"]  # lw0 = dernière minute, lw3 = reste de la boucle


# ----------------------------------------------------------------------------
# 1. Construction de la table de boucles
# ----------------------------------------------------------------------------
def extract_loops(data_dir):
    """Une ligne par boucle de ski conservée + table des segments (pour last_seg / loop_true)."""
    rows, segs_all = [], []
    drops = {"trop courte": 0, "GPS insuffisant": 0}
    for fp in sorted(glob.glob(str(data_dir / "timeseries" / "R*.parquet"))):
        t = pd.read_parquet(fp).sort_values(["athlete_id", "t_s"])
        rid = t.race_id.iloc[0]  # hypothèse : 1 fichier = 1 course
        t["hr"] = t.hr_bpm.where(t.hr_bpm.between(*HR_RANGE))
        # identifiant de segment = compteur de changements de secteur, par athlète
        t["seg"] = (t.sector != t.groupby("athlete_id").sector.shift()).groupby(t.athlete_id).cumsum()
        ski = t[t.sector == "ski"]

        segs = ski[["athlete_id", "seg"]].drop_duplicates()
        segs["race_id"] = rid
        segs["last_seg"] = segs.groupby("athlete_id").seg.transform("max")
        segs["loop_true"] = segs.groupby("athlete_id").seg.rank(method="first").astype(int)
        segs_all.append(segs)

        for (a, s), g in ski.groupby(["athlete_id", "seg"]):
            if len(g) < MIN_LOOP_S:  # len(g) = durée en s, suppose 1 Hz sans trou
                drops["trop courte"] += 1
                continue
            v, h = g.gps_speed_ms.to_numpy(), g.hr.to_numpy()
            w = [v[-WIN:], v[-2 * WIN:-WIN], v[-3 * WIN:-2 * WIN], v[:-3 * WIN]]
            if any(np.isfinite(x).sum() < MIN_FINITE * len(x) for x in w):
                drops["GPS insuffisant"] += 1
                continue
            rows.append((rid, a, s, len(g), len(w[3]), np.nanmean(h[:10]), np.nanmean(h[-10:]),
                         np.nanmean(h), *[np.nanmean(x) for x in w]))
    L = pd.DataFrame(rows, columns=["race_id", "athlete_id", "seg", "dur", "Lrest", "hr_start",
                                    "hr_end", "hr_mean", "v0", "v1", "v2", "v3"])
    return L, pd.concat(segs_all), drops


def build_loops(data_dir, races):
    L, segs, drops = extract_loops(data_dir)
    print("boucles écartées:", drops)
    # on retire la dernière boucle de chaque course (finit à l'arrivée, pas au pas de tir)
    L = L.merge(segs[["race_id", "athlete_id", "seg", "last_seg", "loop_true"]],
                on=["race_id", "athlete_id", "seg"])
    L = L[L.seg < L.last_seg].copy()
    # ATTENTION : "loop" = rang parmi les boucles CONSERVÉES ; "loop_true" = vrai rang de la boucle.
    # Si une boucle a été écartée (courte / GPS), les deux diffèrent.
    L["loop"] = L.groupby(["race_id", "athlete_id"]).seg.rank(method="first").astype(int)
    print(f"boucles dont le rang 'loop' != vrai rang: {(L['loop'] != L['loop_true']).mean():.1%}")
    L["format"] = L.race_id.map(races.format)
    L["rl"] = L.race_id + "_" + L["loop"].astype(str)   # course x boucle
    L["ar"] = L.race_id + "_" + L.athlete_id            # athlète x course
    # vitesse relative = log-vitesse moins la moyenne du peloton sur la même boucle/fenêtre
    for k in range(4):
        x = np.log(L[f"v{k}"])
        L[f"lw{k}"] = x - x.groupby(L.rl).transform("mean")
    L["lw0_ak"] = L.lw0 * (L.athlete_id == ATHLETE)
    needed = ["hr_start", "hr_end", "hr_mean", *WINDOWS]
    return L.dropna(subset=needed).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Estimation vitesse relative -> FC de fin de boucle
# ----------------------------------------------------------------------------
def fit(g, spec, extra=""):
    """Spec A : effets fixes boucle-de-course + athlète (MCO).
    Spec B : variables centrées par athlète x course, effets fixes boucle-de-course.
    Erreurs-types clusterisées par course dans les deux cas."""
    cl = pd.factorize(g.race_id)[0]
    if spec == "A":
        f = "hr_end ~ lw0 + lw1 + lw2 + lw3 + hr_start" + extra + " + C(rl) + C(athlete_id)"
        return smf.ols(f, g).fit(cov_type="cluster", cov_kwds={"groups": cl})
    cols = ["hr_end", *WINDOWS, "hr_start"]
    z = (g[cols] - g.groupby("ar")[cols].transform("mean")).assign(rl=g.rl.values)
    return smf.ols("hr_end ~ lw0 + lw1 + lw2 + lw3 + hr_start + C(rl) - 1", z).fit(
        cov_type="cluster", cov_kwds={"groups": cl})


def _s_per_bpm(L_s, b, se):
    """Secondes par bpm = L / b ; IC par inversion de l'IC de b (infini si l'IC contient 0)."""
    if b - 1.96 * se > 0:
        return L_s / b, L_s / (b + 1.96 * se), L_s / (b - 1.96 * se)
    return L_s / b, np.nan, np.inf


def report(g, label, spec):
    m = fit(g, spec)
    T = g.dur.mean()
    Ls = [WIN, WIN, WIN, g.Lrest.mean()]
    print(f"\n{label} | spec {spec} | hr_start coef {m.params['hr_start']:.2f} (SE {m.bse['hr_start']:.2f})")
    for k in range(4):
        b, se = m.params[f"lw{k}"], m.bse[f"lw{k}"]
        est, lo, hi = _s_per_bpm(Ls[k], b, se)
        print(f"  lw{k} (L={Ls[k]:.0f}s): b={b:6.1f} (SE {se:4.1f}) -> {est:6.2f} s/bpm [{lo:.2f} ; {hi:.2f}]")
    tt = m.t_test("lw0 + lw1 + lw2 + lw3 = 0")
    bs, ss = float(tt.effect[0]), float(tt.sd[0][0])
    est, lo, hi = _s_per_bpm(T, bs, ss)
    print(f"  allure uniforme sur la boucle: sum b={bs:6.1f} (SE {ss:4.1f}) -> {est:6.2f} s/bpm [{lo:.2f} ; {hi:.2f}]")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "candidate" / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "loops2.parquet")
    args = ap.parse_args()

    races = pd.read_csv(args.data / "races.csv").set_index("race_id")
    L = build_loops(args.data, races)
    L.to_parquet(args.out)

    print("n boucles:", len(L), "| par format:", L.format.value_counts().to_dict())
    print("SD log-vitesse relative (%):", {w: round(L[w].std() * 100, 2) for w in WINDOWS})
    print("corr entre fenêtres:\n", L[WINDOWS].corr().round(2))

    for spec in ["A", "B"]:
        for fmt, g in L.groupby("format"):
            report(g, fmt, spec)
        report(L, "TOUS FORMATS", spec)

    m = fit(L, "A", " + lw0_ak")
    print(f"\nÅkerman, pente lw0 en plus de la moyenne: {m.params['lw0_ak']:+.1f} "
          f"(SE {m.bse['lw0_ak']:.1f}) | pente de base {m.params['lw0']:.1f}")


if __name__ == "__main__":
    main()