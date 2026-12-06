from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def resolve_data_dir(explicit_dir: str | None) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    if explicit_dir:
        p = Path(explicit_dir)
        return p if p.is_absolute() else (repo_root / p).resolve()
    for candidate in [
        repo_root / "candidate" / "data",
        repo_root / "data",
        Path.cwd() / "candidate" / "data",
        Path.cwd() / "data",
    ]:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("Impossible de trouver le dossier data (ni candidate/data ni data).")


def safe_nanmean(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.mean(valid)) if valid.size > 0 else np.nan


def compute_impact_for_speed_boost(data_dir: Path, speed_boost_pct: float = 2.0) -> list[dict]:
    """
    Calcule l'effet en bpm à l'arrivée au pas de tir d'une hausse d'allure de +speed_boost_pct %
    (approximée en log-vitesse par log(1 + speed_boost_pct / 100)) selon le moment de la boucle.
    """
    races = pd.read_csv(data_dir / "races.csv")
    race_fmt = dict(zip(races["race_id"], races["format"]))
    ts_files = sorted((data_dir / "timeseries").glob("R*.parquet"))

    rows: list[dict] = []
    for path in ts_files:
        race_id = path.stem
        if race_id not in race_fmt:
            continue

        df = pd.read_parquet(path, columns=["athlete_id", "t_s", "sector", "gps_speed_ms", "hr_bpm"])
        df = df.sort_values(["athlete_id", "t_s"]).reset_index(drop=True)

        hr = df["hr_bpm"].astype(float).where(lambda s: (s >= 30.0) & (s <= 220.0), np.nan)
        spd = df["gps_speed_ms"].astype(float).where(lambda s: s > 0.2, np.nan)
        log_spd = np.log(spd)

        for ath_id, g_ath in df.groupby("athlete_id", sort=False):
            seg_id = g_ath["sector"].ne(g_ath["sector"].shift()).cumsum()
            ski_segs = [
                seg_df for _, seg_df in g_ath.groupby(seg_id, sort=False)
                if str(seg_df["sector"].iloc[0]).lower() == "ski"
            ]
            if len(ski_segs) <= 1:
                continue

            for loop_idx, seg in enumerate(ski_segs[:-1]):
                t = seg["t_s"].to_numpy(dtype=float)
                if len(t) < 2 or float(t[-1] - t[0]) < 240.0:
                    continue

                t_end = t[-1]
                lw2_mask = (t >= t_end - 240.0) & (t < t_end - 120.0)
                lw3_mask = t < t_end - 240.0
                if not np.any(lw3_mask):
                    lw2_mask = np.zeros_like(t, dtype=bool)
                    lw3_mask = t < t_end - 120.0

                masks = {
                    "lw0": (t >= t_end - 60.0) & (t <= t_end),
                    "lw1": (t >= t_end - 120.0) & (t < t_end - 60.0),
                    "lw2": lw2_mask,
                    "lw3": lw3_mask,
                }

                idx_map = seg.index
                lspd_seg = log_spd.loc[idx_map].to_numpy(dtype=float)
                hr_seg = hr.loc[idx_map].to_numpy(dtype=float)

                ok = True
                means = {}
                for k, m in masks.items():
                    if not np.any(m):
                        means[k] = np.nan
                        continue
                    sub = lspd_seg[m]
                    if float(np.mean(np.isfinite(sub))) < 0.70:
                        ok = False
                        break
                    means[k] = safe_nanmean(sub)
                if not ok:
                    continue

                hr_start = safe_nanmean(hr_seg[t <= (t[0] + 10.0)])
                hr_end = safe_nanmean(hr_seg[t >= (t[-1] - 10.0)])
                if not (np.isfinite(hr_start) and np.isfinite(hr_end)):
                    continue

                rows.append({
                    "race_id": race_id,
                    "athlete_id": ath_id,
                    "race_loop": f"{race_id}__{loop_idx}",
                    "hr_start": hr_start,
                    "hr_end": hr_end,
                    "lw0_raw": means["lw0"],
                    "lw1_raw": means["lw1"],
                    "lw2_raw": means["lw2"],
                    "lw3_raw": means["lw3"],
                })

    df_loops = pd.DataFrame(rows)
    for k in ["lw0", "lw1", "lw2", "lw3"]:
        df_loops[k] = df_loops[f"{k}_raw"] - df_loops.groupby("race_loop")[f"{k}_raw"].transform("mean")
    df_loops = df_loops.dropna(subset=["hr_start", "hr_end", "lw0", "lw1", "lw2", "lw3"]).reset_index(drop=True)

    model = smf.ols(
        "hr_end ~ lw0 + lw1 + lw2 + lw3 + hr_start + C(race_loop) + C(athlete_id)",
        data=df_loops,
    ).fit(cov_type="cluster", cov_kwds={"groups": df_loops["race_id"]})

    d_log = float(np.log1p(speed_boost_pct / 100.0))

    # Regroupe lw2 + lw3 ("Début et milieu de boucle") en conservant la valeur estimée
    b_lw0 = float(model.params["lw0"])
    se_lw0 = float(model.bse["lw0"])

    b_lw1 = float(model.params["lw1"])
    se_lw1 = float(model.bse["lw1"])

    b_early = float(model.params["lw2"] + model.params["lw3"])
    cov = model.cov_params()
    var_early = float(
        cov.loc["lw2", "lw2"] + cov.loc["lw3", "lw3"] + 2.0 * cov.loc["lw2", "lw3"]
    )
    se_early = float(np.sqrt(max(var_early, 0.0)))

    items = [
        ("Début et milieu de boucle\n(avant les 2 dernières min)", b_early * d_log, se_early * d_log, False),
        ("1 à 2 min avant le tir\n(60-120 s avant l'arrivée)", b_lw1 * d_log, se_lw1 * d_log, False),
        ("Dernière minute\n(0-60 s avant le tir)", b_lw0 * d_log, se_lw0 * d_log, True),
    ]
    return [
        {
            "label": lbl,
            "bpm": val,
            "err": err,
            "is_last_min": is_last,
        }
        for lbl, val, err, is_last in items
    ]


def build_athlete_figure(data: list[dict], speed_boost_pct: float, out_png: Path) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    fig.subplots_adjust(left=0.31, right=0.88, top=0.76, bottom=0.18)

    y = np.arange(len(data))
    vals = [d["bpm"] for d in data]
    errs = [d["err"] for d in data]
    colors = ["#DC2626" if d["is_last_min"] else "#94A3B8" for d in data]

    bars = ax.barh(y, vals, height=0.52, color=colors, edgecolor="none", zorder=3)
    ax.errorbar(
        vals,
        y,
        xerr=errs,
        fmt="none",
        ecolor="#1E293B",
        elinewidth=1.5,
        capsize=4,
        zorder=4,
    )

    ax.axvline(0.0, color="#475569", linewidth=1.0, zorder=2)
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#94A3B8", zorder=0)

    for bar, d in zip(bars, data):
        w = bar.get_width()
        top_x = max(w, 0.0) + d["err"] + 0.06
        ax.text(
            top_x,
            bar.get_y() + bar.get_height() / 2,
            f"+{d['bpm']:.1f} bpm",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="bold" if d["is_last_min"] else "normal",
            color="#991B1B" if d["is_last_min"] else "#334155",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([d["label"] for d in data], fontsize=10, color="#0F172A")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", labelsize=9.5, colors="#475569")
    ax.set_xlabel("Cardio en plus à l'arrivée au pas de tir (bpm)", fontsize=10, color="#1E293B", labelpad=8)
    ax.set_xlim(0.0, max(vals) + max(errs) + 0.45)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Si tu accélères de +{speed_boost_pct:.0f} %, la dernière minute pèse le plus sur ton cardio au tir",
        fontsize=12.5,
        fontweight="bold",
        x=0.05,
        ha="left",
        y=0.93,
        color="#0F172A",
    )
    ax.text(
        0.05,
        0.85,
        "Consigne : garde ta réserve pour la fin de boucle afin d'arriver plus calme sur le tapis.",
        fontsize=10,
        color="#475569",
        transform=fig.transFigure,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Figure simple pour le coureur sur l'impact de la dernière minute.")
    parser.add_argument("--data", type=str, default=None, help="Chemin vers data ou candidate/data.")
    parser.add_argument("--boost-pct", type=float, default=2.0, help="Hausse de vitesse testée en % (défaut : 2.0).")
    parser.add_argument("--out", type=str, default="outputs/akerman_derniere_minute.png", help="Fichier PNG de sortie.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = resolve_data_dir(args.data)
    out_png = Path(args.out) if Path(args.out).is_absolute() else (repo_root / args.out).resolve()

    data = compute_impact_for_speed_boost(data_dir, speed_boost_pct=args.boost_pct)
    build_athlete_figure(data, speed_boost_pct=args.boost_pct, out_png=out_png)
    print(f"Figure enregistrée : {out_png}")


if __name__ == "__main__":
    main()