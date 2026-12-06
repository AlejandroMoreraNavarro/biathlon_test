from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FORMATS_ORDER = ["individual", "sprint", "pursuit", "mass_start"]
FORMAT_LABELS = {
    "individual": "Individuelle",
    "sprint": "Sprint",
    "pursuit": "Poursuite",
    "mass_start": "Mass Start",
}
PERCENTILES = [50, 75, 90, 95]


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
    raise FileNotFoundError("Dossier data introuvable (ni candidate/data ni data).")


def safe_mean(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.mean(valid)) if valid.size > 0 else np.nan


def extract_hr_metrics(data_dir: Path, athlete_id: str | None = None) -> pd.DataFrame:
    races = pd.read_csv(data_dir / "races.csv")
    race_fmt = dict(zip(races["race_id"], races["format"]))

    ts_files = sorted((data_dir / "timeseries").glob("R*.parquet"))
    if not ts_files:
        raise FileNotFoundError(f"Aucun fichier R*.parquet trouvé dans {data_dir / 'timeseries'}")

    records: list[dict] = []

    for path in ts_files:
        race_id = path.stem
        fmt = race_fmt.get(race_id)
        if fmt not in FORMATS_ORDER:
            continue

        df = pd.read_parquet(path, columns=["athlete_id", "t_s", "sector", "hr_bpm"])
        if athlete_id:
            df = df[df["athlete_id"] == athlete_id]
        if df.empty:
            continue

        df = df.sort_values(["athlete_id", "t_s"]).reset_index(drop=True)
        hr = df["hr_bpm"].astype(float).where(lambda s: (s >= 30.0) & (s <= 220.0), np.nan)
        df["hr_clean"] = hr

        for ath_id, g_ath in df.groupby("athlete_id", sort=False):
            seg_id = g_ath["sector"].ne(g_ath["sector"].shift()).cumsum()
            ski_segs = [
                seg_df for _, seg_df in g_ath.groupby(seg_id, sort=False)
                if str(seg_df["sector"].iloc[0]).lower() == "ski"
            ]
            if not ski_segs:
                continue

            # FC moyenne de ski sur l'ensemble des segments de ski de l'athlète dans la course
            all_ski_hr = np.concatenate([s["hr_clean"].to_numpy(dtype=float) for s in ski_segs])
            hr_ski_mean = safe_mean(all_ski_hr)
            if np.isfinite(hr_ski_mean):
                records.append({
                    "race_id": race_id,
                    "format": fmt,
                    "athlete_id": ath_id,
                    "metric": "FC moyenne ski",
                    "hr_bpm": hr_ski_mean,
                })

            # FC pré-tir : moyenne des 10 dernières secondes de chaque boucle menant à un pas de tir
            # (on exclut la dernière boucle qui finit à l'arrivée)
            for loop_idx, seg in enumerate(ski_segs[:-1]):
                t = seg["t_s"].to_numpy(dtype=float)
                h = seg["hr_clean"].to_numpy(dtype=float)
                if len(t) == 0:
                    continue
                pre_shot_mask = t >= (t[-1] - 10.0)
                hr_pre = safe_mean(h[pre_shot_mask])
                if np.isfinite(hr_pre):
                    records.append({
                        "race_id": race_id,
                        "format": fmt,
                        "athlete_id": ath_id,
                        "loop_idx": loop_idx,
                        "metric": "FC pré-tir",
                        "hr_bpm": hr_pre,
                    })

    out = pd.DataFrame(records)
    if out.empty:
        raise RuntimeError("Aucune donnée de FC valide extraite des séries temporelles.")
    return out


def compute_summary_table(df_hr: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for fmt in FORMATS_ORDER:
        for metric in ["FC moyenne ski", "FC pré-tir"]:
            sub = df_hr[(df_hr["format"] == fmt) & (df_hr["metric"] == metric)]["hr_bpm"].to_numpy(dtype=float)
            if sub.size == 0:
                continue
            q50, q75, q90, q95 = np.percentile(sub, PERCENTILES)
            rows.append({
                "format": fmt,
                "format_label": FORMAT_LABELS[fmt],
                "metric": metric,
                "n": int(sub.size),
                "p50_median": round(float(q50), 1),
                "p75": round(float(q75), 1),
                "p90": round(float(q90), 1),
                "p95": round(float(q95), 1),
            })
    return pd.DataFrame(rows)


def print_markdown_table(summary: pd.DataFrame) -> None:
    print("\n| Format | Type de FC | n | Médiane (P50) | P75 | P90 | P95 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for _, r in summary.iterrows():
        print(
            f"| {r['format_label']} | {r['metric']} | {r['n']} | "
            f"{r['p50_median']:.1f} bpm | {r['p75']:.1f} bpm | {r['p90']:.1f} bpm | {r['p95']:.1f} bpm |"
        )


def make_figure(summary: pd.DataFrame, athlete_id: str | None, out_png: Path, out_pdf: Path) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    metrics = ["FC moyenne ski", "FC pré-tir"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), sharey=True)
    fig.subplots_adjust(top=0.79, bottom=0.18, left=0.07, right=0.98, wspace=0.12)

    x = np.arange(len(FORMATS_ORDER))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    width = 0.15
    q_cols = ["p50_median", "p75", "p90", "p95"]
    q_labels = ["Médiane (P50)", "P75", "P90", "P95"]
    palette = ["#93C5FD", "#3B82F6", "#1D4ED8", "#1E3A8A"]

    all_bpm: list[float] = []

    for ax, metric in zip(axes, metrics):
        sub_m = summary[summary["metric"] == metric].set_index("format")
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#94A3B8", zorder=0)

        for q_col, q_lbl, off, col in zip(q_cols, q_labels, offsets, palette):
            vals = [float(sub_m.loc[f, q_col]) if f in sub_m.index else np.nan for f in FORMATS_ORDER]
            all_bpm.extend([v for v in vals if np.isfinite(v)])
            bars = ax.bar(x + off, vals, width=width, label=q_lbl, color=col, zorder=3)
            for b, v in zip(bars, vals):
                if np.isfinite(v) and q_col in ("p50_median", "p95"):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 0.6,
                        f"{v:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#0F172A",
                        fontweight="bold" if q_col == "p95" else "normal",
                    )

        ax.set_title(metric, fontsize=11, fontweight="bold", pad=10, color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels([FORMAT_LABELS[f] for f in FORMATS_ORDER], fontsize=9.5, color="#0F172A")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Fréquence cardiaque (bpm)", fontsize=10, color="#1E293B")

    if all_bpm:
        y_min = max(120.0, float(np.floor((min(all_bpm) - 5.0) / 5.0) * 5.0))
        y_max = float(np.ceil((max(all_bpm) + 5.0) / 5.0) * 5.0)
        axes[0].set_ylim(y_min, y_max)

    scope = f"Athlète {athlete_id}" if athlete_id else "Tous athlètes (séries 1 Hz)"
    fig.suptitle(
        f"Distributions de FC par format : médiane, P75, P90 et P95 ({scope})",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
        color="#0F172A",
    )
    fig.text(
        0.07,
        0.84,
        "FC moyenne ski : moyenne sur les segments de ski  |  FC pré-tir : moyenne sur les 10 s avant la fin de boucle (entrée au tir).",
        fontsize=9,
        color="#475569",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.03))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

    parser = argparse.ArgumentParser(
        description="Calcule et trace les distributions (P50, P75, P90, P95) de FC ski et FC pré-tir par format."
    )
    parser.add_argument("--data", type=str, default=None, help="Chemin vers data ou candidate/data.")
    parser.add_argument("--athlete", type=str, default=None, help="Filtrer sur un athlète (ex. ATH426).")
    parser.add_argument("--out-dir", type=str, default="outputs", help="Dossier de sortie.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = resolve_data_dir(args.data)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (repo_root / args.out_dir).resolve()

    df_hr = extract_hr_metrics(data_dir, athlete_id=args.athlete)
    summary = compute_summary_table(df_hr)
    print_markdown_table(summary)

    suffix = f"_{args.athlete}" if args.athlete else "_all"
    out_csv = out_dir / f"hr_distributions_by_format{suffix}.csv"
    out_json = out_dir / f"hr_distributions_by_format{suffix}.json"
    out_png = out_dir / f"hr_distributions_by_format{suffix}.png"
    out_pdf = out_dir / f"hr_distributions_by_format{suffix}.pdf"

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    out_json.write_text(
        json.dumps(
            {
                "athlete_filter": args.athlete,
                "definitions": {
                    "fc_moyenne_ski": "Moyenne de hr_bpm (30-220 bpm) sur les segments secteur == 'ski'",
                    "fc_pre_tir": "Moyenne de hr_bpm (30-220 bpm) sur les 10 dernières secondes de chaque boucle de ski hors dernière boucle",
                },
                "rows": summary.to_dict(orient="records"),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    make_figure(summary, args.athlete, out_png, out_pdf)

    print(f"\nCSV  : {out_csv}")
    print(f"JSON : {out_json}")
    print(f"PNG  : {out_png}")
    print(f"PDF  : {out_pdf}")


if __name__ == "__main__":
    main()