# scripts/conseil_tir.py
# ex : python scripts/conseil_tir.py --format individual --wind 4.6
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from modele_tir import LAYOUT, load_model, predict_hit

D = "candidate/data"
RID = {"individual": "R37", "sprint": "R38", "pursuit": "R39", "mass_start": "R40"}
floats = lambda s: [float(x) for x in s.split(",")]


def resolve_data_dir() -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in [
        repo_root / D,
        repo_root / "data",
        Path.cwd() / D,
        Path.cwd() / "data",
    ]:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("Dossier data introuvable (ni candidate/data ni data).")


def save_side_by_side_curves(
    hr_grid: np.ndarray,
    p_vs_hr: np.ndarray,
    setup_grid: np.ndarray,
    p_vs_setup: np.ndarray,
    athlete: str,
    fmt: str,
    wind: float,
    hr0: float,
    setup0: float,
    out_png: Path,
    out_pdf: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, (ax_hr, ax_setup) = plt.subplots(1, 2, figsize=(12.2, 5.4), sharey=True)
    fig.subplots_adjust(top=0.70, bottom=0.17, left=0.08, right=0.97, wspace=0.14)

    all_p = np.concatenate([p_vs_hr, p_vs_setup]) * 100.0
    p_min = max(0.0, float(np.floor((np.min(all_p) - 2.0) / 2.0) * 2.0))
    p_max = min(100.0, float(np.ceil((np.max(all_p) + 2.5) / 2.0) * 2.0))

    # --- Panneau gauche : P(touche) en fonction de la FC pré-tir ---
    y_hr = p_vs_hr * 100.0
    ax_hr.plot(hr_grid, y_hr, marker="o", linewidth=2.3, markersize=6, color="#1D4ED8", zorder=3)
    ax_hr.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=2)
    ax_hr.grid(True, linestyle=":", alpha=0.5, color="#94A3B8", zorder=0)

    for x_val, y_val in zip(hr_grid, y_hr):
        ax_hr.annotate(
            f"{y_val:.1f}%",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(0, 8 if x_val <= 0 else -14),
            ha="center",
            fontsize=8.5,
            fontweight="bold" if abs(x_val) < 1e-6 else "normal",
            color="#0F172A",
        )

    ax_hr.set_title(
        "Selon la FC à l'arrivée au tir\n(à temps d'installation habituel)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax_hr.set_xlabel("Écart de FC pré-tir vs habituel (bpm)", fontsize=9.5, color="#1E293B", labelpad=6)
    ax_hr.set_ylabel("Probabilité moyenne de toucher par balle (%)", fontsize=9.5, color="#1E293B")
    ax_hr.set_ylim(p_min, p_max)
    ax_hr.spines["top"].set_visible(False)
    ax_hr.spines["right"].set_visible(False)

    # --- Panneau droit : P(touche) en fonction du temps d'installation ---
    y_setup = p_vs_setup * 100.0
    ax_setup.plot(setup_grid, y_setup, marker="s", linewidth=2.3, markersize=6, color="#0F766E", zorder=3)
    ax_setup.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=2)
    ax_setup.grid(True, linestyle=":", alpha=0.5, color="#94A3B8", zorder=0)

    for x_val, y_val in zip(setup_grid, y_setup):
        ax_setup.annotate(
            f"{y_val:.1f}%",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(0, 8 if x_val >= 0 else -14),
            ha="center",
            fontsize=8.5,
            fontweight="bold" if abs(x_val) < 1e-6 else "normal",
            color="#0F172A",
        )

    ax_setup.set_title(
        "Selon le temps d'installation au tir\n(à FC pré-tir habituelle)",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax_setup.set_xlabel("Écart de temps d'installation vs habituel (s)", fontsize=9.5, color="#1E293B", labelpad=6)
    ax_setup.set_ylim(p_min, p_max)
    ax_setup.spines["top"].set_visible(False)
    ax_setup.spines["right"].set_visible(False)

    fig.suptitle(
        f"Réussite au tir selon la FC et l'installation — {athlete} ({fmt}, vent {wind:.1f} m/s)",
        fontsize=12,
        fontweight="bold",
        y=0.95,
        color="#0F172A",
    )
    fig.text(
        0.08,
        0.86,
        f"Repères habituels : FC pré-tir = {hr0:.0f} bpm (0 bpm)  |  Installation avant 1re balle = {setup0:.1f} s (0 s).",
        fontsize=9.5,
        color="#475569",
    )
    fig.text(
        0.08,
        0.03,
        "Lecture : baisser la FC pré-tir (à gauche) ou prendre un peu plus d'installation (à droite) augmente P(touche) dans le modèle de tir.",
        fontsize=8.5,
        color="#475569",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def save_heatmap_2d(
    setup_grid: np.ndarray,
    hr_grid: np.ndarray,
    pbar: np.ndarray,
    athlete: str,
    fmt: str,
    wind: float,
    out_png: Path,
    out_pdf: Path,
) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    fig.subplots_adjust(top=0.84, bottom=0.15, left=0.14, right=0.94)

    pct = pbar * 100.0
    im = ax.imshow(
        pct,
        origin="lower",
        aspect="auto",
        cmap="YlGnBu",
    )
    ax.set_xticks(np.arange(len(hr_grid)))
    ax.set_xticklabels([f"{h:+.0f}" for h in hr_grid], fontsize=9)
    ax.set_yticks(np.arange(len(setup_grid)))
    ax.set_yticklabels([f"{s:+.0f}" for s in setup_grid], fontsize=9)

    for i in range(len(setup_grid)):
        for j in range(len(hr_grid)):
            val = pct[i, j]
            txt_color = "white" if val > (np.max(pct) + np.min(pct)) / 2.0 else "#0F172A"
            is_ref = abs(setup_grid[i]) < 1e-6 and abs(hr_grid[j]) < 1e-6
            label = f"{val:.1f}%\n(réf.)" if is_ref else f"{val:.1f}%"
            ax.text(j, i, label, ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if is_ref else "normal", color=txt_color)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("P(touche) moyenne (%)", fontsize=9)

    ax.set_xlabel("Écart de FC pré-tir vs habituel (bpm)", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Écart d'installation vs habituel (s)", fontsize=9.5)
    ax.set_title(
        f"Carte P(touche) : installation × FC pré-tir — {athlete} ({fmt}, vent {wind:.1f} m/s)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--athlete", default="ATH426")
    ap.add_argument("--format", required=True, choices=list(LAYOUT))
    ap.add_argument("--wind", type=float, default=None, help="m/s ; défaut = prévision de final_week.json")
    ap.add_argument("--setups", default="-4,-2,0,2,4", help="Δ temps de préparation (s) vs habituel")
    ap.add_argument("--hrs", default="-4,-2,0,2,4", help="Δ FC pré-tir (bpm) vs habituel")
    ap.add_argument("--out-dir", default="outputs", help="Dossier de sortie des figures")
    ap.add_argument("--no-plots", action="store_true", help="Désactive l'enregistrement des figures")
    a = ap.parse_args()

    data_dir = resolve_data_dir()
    model = load_model()
    mu = model["mu"]
    hrmax = float(pd.read_csv(data_dir / "athletes.csv").set_index("athlete_id").loc[a.athlete, "hr_max_test_bpm"])

    wind = a.wind
    if wind is None:
        fw = json.loads((data_dir / "final_week.json").read_text(encoding="utf-8"))
        wind = {p["race_id"]: p["forecast"]["wind_ms"] for p in fw["program"]}[RID[a.format]]

    setup0 = float(mu["setup_s"][a.athlete])
    hr0 = float(mu["hr_pre_pct"][a.athlete]) * hrmax

    s_vec = np.array(floats(a.setups), dtype=float)
    h_vec = np.array(floats(a.hrs), dtype=float)
    S_ = s_vec[:, None]
    H_ = h_vec[None, :]
    layout = LAYOUT[a.format]
    nb = len(layout)

    p_b = [
        predict_hit(model, a.athlete, pos, k, a.format, wind, setup0 + S_, (hr0 + H_) / hrmax)
        for k, pos in enumerate(layout, 1)
    ]  # chaque (n_setup, n_hr)
    pbar = np.mean(p_b, 0)  # P(touche) moyenne par balle

    if a.format == "individual":
        pen = sum(60 * 5 * (1 - p) for p in p_b)
    else:  # tour de 150 m, mêmes constantes que optim_course
        pen = sum(17.1 * 5 * (1 - p) + 4 * (1 - p**5) for p in p_b)
    net = pen + nb * S_  # pénalités attendues + temps de setup ajouté

    idx = [f"setup {s:+.0f} s" for s in S_[:, 0]]
    col = [f"FC {h:+.0f} bpm" for h in H_[0]]
    print(f"{a.athlete} | {a.format} | vent {wind} m/s | habituel : setup {setup0:.1f} s, FC pré-tir {hr0:.0f} bpm")
    if wind > 5.3:
        print("ATTENTION : vent au-delà du max observé (5,3 m/s) : extrapolation.")
    print("\nP(touche) moyenne par balle (%)\n", pd.DataFrame(pbar * 100, idx, col).round(1))

    i_zero = int(np.argmin(np.abs(s_vec)))
    j_zero = int(np.argmin(np.abs(h_vec)))
    ref_net = net[i_zero, j_zero]

    print(
        "\nTemps net attendu vs référence (s) : pénalités + setup ajouté, <0 = mieux. "
        "Ignore le coût de ski d'une FC plus basse.\n",
        pd.DataFrame(net - ref_net, idx, col).round(1),
    )

    i, j = np.unravel_index(pbar.argmax(), pbar.shape)
    k_idx, l_idx = np.unravel_index(net.argmin(), net.shape)
    ref_p = pbar[i_zero, j_zero]
    print(
        f"\nMeilleure P(touche) : setup {S_[i, 0]:+.0f} s, FC {H_[0][j]:+.0f} bpm -> {pbar[i, j] * 100:.1f} % "
        f"(habituel {ref_p * 100:.1f} %)."
    )
    print(
        f"Meilleur temps net  : setup {S_[k_idx, 0]:+.0f} s, FC {H_[0][l_idx]:+.0f} bpm -> {net[k_idx, l_idx] - ref_net:+.1f} s."
    )
    print("Associations observationnelles (non causales) ; le vent n'est pas validé hors échantillon.")

    if not a.no_plots:
        repo_root = Path(__file__).resolve().parent.parent
        out_dir = Path(a.out_dir) if Path(a.out_dir).is_absolute() else (repo_root / a.out_dir).resolve()
        stem = f"conseil_tir_{a.athlete}_{a.format}_wind{wind:.1f}".replace(".", "p")

        p_vs_hr = pbar[i_zero, :]
        p_vs_setup = pbar[:, j_zero]

        save_side_by_side_curves(
            hr_grid=h_vec,
            p_vs_hr=p_vs_hr,
            setup_grid=s_vec,
            p_vs_setup=p_vs_setup,
            athlete=a.athlete,
            fmt=a.format,
            wind=wind,
            hr0=hr0,
            setup0=setup0,
            out_png=out_dir / f"{stem}_courbes.png",
            out_pdf=out_dir / f"{stem}_courbes.pdf",
        )
        save_heatmap_2d(
            setup_grid=s_vec,
            hr_grid=h_vec,
            pbar=pbar,
            athlete=a.athlete,
            fmt=a.format,
            wind=wind,
            out_png=out_dir / f"{stem}_grille2d.png",
            out_pdf=out_dir / f"{stem}_grille2d.pdf",
        )
        print(f"\nFigures enregistrées dans : {out_dir}")
        print(f"  - {stem}_courbes.png / .pdf")
        print(f"  - {stem}_grille2d.png / .pdf")


if __name__ == "__main__":
    main()