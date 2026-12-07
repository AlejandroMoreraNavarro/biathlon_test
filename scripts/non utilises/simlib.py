# scripts/simlib.py 
import sys, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

D = "candidate/data"; AK = "ATH426"
B_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 20   # nb de rééchantillonnages (0 = pas de bootstrap)
S_MAIN, S_BOOT = 5000, 1500

res = pd.read_csv(f"{D}/results.csv"); races = pd.read_csv(f"{D}/races.csv")
ath = pd.read_csv(f"{D}/athletes.csv")
std = pd.read_csv(f"{D}/standings_before_final.csv").sort_values("rank")
fw = json.load(open(f"{D}/final_week.json"))
ids = std.athlete_id.tolist(); N = len(ids); iak = ids.index(AK)
pts0 = std.set_index("athlete_id").points.reindex(ids).values.astype(float)
PT = np.zeros(N + 1); PT[:40] = fw["rules"]["points_by_rank"]
WIND = {p["race_id"]: p["forecast"]["wind_ms"] for p in fw["program"]}
HRMAX = float(ath.set_index("athlete_id").loc[AK, "hr_max_test_bpm"])
# --- levier d'allure : COST = 60 / b, b = pente de lw0 (bpm par unité de log-vitesse) ---
B_A, B_B = (31.2, 2.2), (18.5, 2.8)      # (b, SE) pooled, spec A et B
B_LW0 = 0.5 * (B_A[0] + B_B[0])          # défaut = milieu A/B (choix arbitraire) ≈ 24,9
CAP_V = 0.126                            # plafond : 2 x SD intra-Åkerman (6,29 %), convention

def dh_eff(dhr):                         # bpm effectifs, plafonnés à la plage de vitesse observée
    return float(np.sign(dhr) * min(abs(dhr), CAP_V * B_LW0))

def ski_delta(dhr):                      # s gagnées/perdues par boucle (dernière minute), exact en log
    return 60.0 * (np.exp(dhr / B_LW0) - 1.0)
LAY = {"individual": [0, 1, 0, 1], "sprint": [0, 1], "pursuit": [0, 0, 1, 1], "mass_start": [0, 0, 1, 1]}
FM = ["individual", "sprint", "pursuit", "mass_start"]
rk = lambda t: t.argsort(1).argsort(1)
pts = lambda r: PT[np.minimum(r, N)]

# ---------- données ski (calculées une fois) ----------
mc = [c for c in res.columns if c.startswith("misses_bout")]
res[mc] = res[mc].fillna(0)
f = res[res.status == "FIN"].merge(races[["race_id", "format"]], on="race_id")
pen_h = sum((4 + 17.1 * f[c]) * (f[c] > 0) for c in mc)
f["ski_s"] = np.where(f.format == "individual", f.time_s - 60 * f.misses_total, f.time_s - pen_h)
f["ly"] = np.log(f.ski_s)
f["rel"] = f.ly - f.groupby("race_id").ly.transform("mean")
f_by = dict(tuple(f.groupby("race_id")))
RACES_BY_FMT = {k: sorted(g.race_id.unique()) for k, g in f.groupby("format")}

# ---------- données tir (calculées une fois ; centrages faits sur tout l'historique) ----------
import modele_tir as MT
d = MT.load_data()                         # mêmes données, même filtrage que modele_tir
d_by = dict(tuple(d.groupby("race_id")))   # le centrage est refait dans MT.fit

def eb(est, se, floor):
    """shrinkage empirique-Bayes : renvoie (estimation shrinkée, SE a posteriori)"""
    mu = est.mean(); tau2 = max(est.var() - (se**2).mean(), floor)
    B = tau2 / (tau2 + se**2)
    return mu + B * (est - mu), np.sqrt(B) * se

def fit(rids, verbose=False):
    fs = pd.concat([f_by[r] for r in rids if r in f_by])
    ds = pd.concat([d_by[r] for r in rids if r in d_by])
    # ski : niveau athlète par format, shrinké
    SKI = {}
    for fmt, g in fs.groupby("format"):
        a = g.groupby("athlete_id").rel.mean().reindex(ids)
        n = g.groupby("athlete_id").size().reindex(ids).fillna(0).clip(lower=1)
        r = g.rel - g.athlete_id.map(a)
        sd = np.sqrt((r**2).sum() / (len(g) - g.athlete_id.nunique() - g.race_id.nunique() + 1))
        a_sh, se_sh = eb(a.fillna(0).values, (sd / np.sqrt(n)).values, 1e-8)
        SKI[fmt] = dict(a=a_sh, se=se_sh, sd=sd, T0=g.ski_s.median())
        if verbose:
            print(f"ski {fmt}: SD forme du jour {sd:.4f} | SD niveaux (shrinkés) {a_sh.std():.4f} | T0 {SKI[fmt]['T0']:.0f} s")
    # tir
        m, mu = MT.fit(ds)                     # EXACTEMENT le modèle de modele_tir.py
    M = MT.to_dict(m, mu); p = M["params"]; lv = M["ath"]
    lmean = np.mean([v[0] for v in lv.values()]); smax = max(v[1] for v in lv.values())
    P = dict(SKI=SKI,
             A=np.array([lv.get(a, (lmean, smax))[0] for a in ids]),
             A_SD=np.array([lv.get(a, (lmean, smax))[1] for a in ids]),
             FMT={f: p.get(f"C(format)[T.{f}]", 0.0) for f in FM},
             bpos=p["C(position)[T.standing]"], bb=p["bout"], bw=p["station_wind_ms"],
             bhr=p["hr_c"], bset=p["setup_c"])
    if verbose:
        print(f"tir : setup_c {p['setup_c']:+.4f} | hr_c {p['hr_c']:+.2f} | vent {p['station_wind_ms']:+.4f}"
              f" | debout {p['C(position)[T.standing]']:+.3f} | bout {p['bout']:+.3f}")
    return P

# ---------- simulateur ----------
def simulate(P, S=5000, seed=1, wind=None, wind_shift=0.0, wind_sd=1.0, dhr=0.0, eff=1.0, lever=(),
             dset=0.0, lever_s=()):
    rng = np.random.default_rng(seed)
    dh = dh_eff(dhr)
    store = {}
    wd = wind or WIND; SKI = P["SKI"]
    a_sh = P["A"] + P["A_SD"] * rng.standard_normal((S, N))
    sk = {k: v["a"] + v["se"] * rng.standard_normal((S, N)) for k, v in SKI.items()}

    def run(fmt, rid):
        w = np.maximum(0, wd[rid] + wind_shift + wind_sd * rng.standard_normal((S, 1)))
        nb = len(LAY[fmt]); pen = np.zeros((S, N)); miss = np.zeros((S, N))
        for b, stand in enumerate(LAY[fmt]):
            lg = a_sh + P["FMT"][fmt] + P["bpos"] * stand + P["bb"] * (b + 1) + P["bw"] * w
            if fmt in lever:
                lg[:, iak] += -P["bhr"] * eff * dh / HRMAX
            if fmt in lever_s:
                lg[:, iak] += P["bset"] * dset
            p = 1 / (1 + np.exp(-lg))
            mm = (rng.random((S, N, 5)) > p[:, :, None]).sum(2)
            miss += mm; pen += np.where(mm > 0, 4 + 17.1 * mm, 0)
        ski = SKI[fmt]["T0"] * np.exp(sk[fmt] + SKI[fmt]["sd"] * rng.standard_normal((S, N)))
        if fmt in lever:
            ski[:, iak] += nb * ski_delta(dh)
        if fmt in lever_s:
            ski[:, iak] += dset * nb
        tm = ski + (60 * miss if fmt == "individual" else pen)
        store[fmt] = (tm[:, iak].copy(), miss[:, iak].copy())
        return tm

    t1 = run("individual", "R37"); p1 = pts(rk(t1))
    t2 = run("sprint", "R38");     p2 = pts(rk(t2))
    off = np.round(t2 - t2.min(1, keepdims=True), 1)
    t3 = run("pursuit", "R39") + off; p3 = pts(rk(t3))
    stage = p1 + p2 + p3
    gen = pts0 + stage + 1e-3 * rng.random((S, N))
    q = np.zeros((S, N), bool); rows = np.arange(S)[:, None]
    q[rows, (-gen).argsort(1)[:, :25]] = True
    sp = np.where(q, -np.inf, stage + 1e-3 * rng.random((S, N)))
    q[rows, (-sp).argsort(1)[:, :5]] = True
    t4 = np.where(q, run("mass_start", "R40"), np.inf)
    p4 = np.where(q, pts(rk(t4)), 0)
    tot = pts0 + p1 + p2 + p3 + p4 + 1e-3 * rng.random((S, N))
    RK = np.stack([rk(t)[:, iak] for t in (t1, t2, t3, t4)], 1) + 1
    return dict(P=[p1, p2, p3, p4], tot=tot, frank=rk(-tot), q=q, RK=RK,
                TI=np.stack([store[k][0] for k in FM], 1),     # temps de course d'Åkerman (hors écart de départ)
                MI=np.stack([store[k][1] for k in FM], 1))     # ses fautes

