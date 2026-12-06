"""modele_course.py : temps de course attendu et fautes attendues d'un athlète.

Assemble quatre briques estimées sur les séries 1 Hz et les résultats :
  1. ski      : log(temps de ski / distance) ~ athlète + course (par format) ;
  2. passage  : temps au pas de tir (médiane athlète x format x position) et pénalités ;
  3. FC       : effet d'un gain de vitesse (3 fenêtres de boucle) sur la FC de fin / moyenne de boucle ;
  4. tir      : P(touche) par balle (modele_tir.predict_hit), fonction de la FC avant tir et du setup.

course_time(M, athlète, format, vent, x, ds) renvoie temps et fautes attendus
(ou, avec n_mc > 0, des tirages Monte-Carlo). Les leviers sont :
  x  = gains de log-vitesse sur (60 dernières s, 60-120 s, reste de la boucle), identiques sur toutes les boucles ;
  ds = variation du temps d'installation au tir (s), identique à chaque passage.

Prérequis (voir README) : loops2.parquet (hr_dynamic.py), shots_features.parquet
(donnees_par_shot.py), modele_tir.py. Usage : python scripts/modele_course.py
Import : import modele_course as MC  (lit les CSV au chargement du module)
"""
import functools
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import modele_tir as MT

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "candidate" / "data"
LOOPS = ROOT / "loops2.parquet"

races = pd.read_csv(f"{D}/races.csv")
res = pd.read_csv(f"{D}/results.csv")
ath = pd.read_csv(f"{D}/athletes.csv").set_index("athlete_id")
R = races.set_index("race_id")
STAGE, FMT, DIST, WIND = R.stage, R.format, R.distance_km, R.station_wind_ms

# Semaine finale (Col des Aiguilles). A vérifier : sprint 9.999 (au lieu de 10.0) est repris tel quel.
DIST_FINAL = {"individual": 20.0, "sprint": 9.999, "pursuit": 12.5, "mass_start": 15.0}
WIND_FINAL = {"individual": 4.6, "sprint": 1.9, "pursuit": 2.2, "mass_start": 1.3}
# HYPOTHESE FIXEE A LA MAIN : s de temps de course par s de setup en plus (la pente estimée est affichée en 2).
SETUP_SLOPE = 1.0
# HYPOTHESE FIXEE A LA MAIN, non estimée : rampe max (+10 %) sur dhr_end selon l'avancement du tir.
HR_BOUT_SLOPE = 0.10
AK = "ATH426"
TRAIN_MAX_STAGE = 7        # train : étapes <= 7 ; test : étapes >= 8
FORMATS = ["individual", "sprint", "pursuit", "mass_start"]
SPECS = "AB"               # spécifications FC ~ vitesse (voir hr_dynamic.py)

mc = [c for c in res.columns if c.startswith("misses_bout")]
res[mc] = res[mc].fillna(0)


def keep_mask(x, by=None, k=5.0):
    """Garde les points à moins de k MAD robustes de la médiane (par groupe si by)."""
    if by is None:
        med, dev = x.median(), (x - x.median()).abs()
        mad = dev.median()
    else:
        med = x.groupby(by).transform("median")
        dev = (x - med).abs()
        mad = dev.groupby(by).transform("median")
    return dev <= k * 1.4826 * np.maximum(mad, 1e-9)


def trim_resid(m, k=4.0):
    """Garde les observations dont le résidu est à moins de k MAD robustes."""
    r = m.resid.abs()
    return r <= k * 1.4826 * r.median()


def _say(verbose, *args):
    if verbose:
        print(*args)


# ---------- 0. tables ski / passages depuis les séries 1 Hz ----------
@functools.lru_cache(maxsize=1)
def tables():
    """P : une ligne par passage au tir (durée au pas de tir, pénalité, fautes, position).
    S : une ligne par athlète et course (temps de ski total, temps officiel)."""
    P, S = [], []
    for fp in sorted(glob.glob(f"{D}/timeseries/R*.parquet")):
        t = (pd.read_parquet(fp, columns=["race_id", "athlete_id", "t_s", "sector"])
             .sort_values(["athlete_id", "t_s"]))
        rid = t.race_id.iloc[0]
        t["seg"] = (t.sector != t.groupby("athlete_id").sector.shift()).groupby(t.athlete_id).cumsum()
        g = t.groupby(["athlete_id", "seg", "sector"]).size().rename("dur").reset_index()
        g["k"] = (g.sector == "range").groupby(g.athlete_id).cumsum()   # n° du passage (la pénalité suit son passage)
        g["race_id"] = rid
        rg = (g[g.sector == "range"].rename(columns={"dur": "range_s", "k": "bout"})
              [["race_id", "athlete_id", "bout", "range_s"]])
        pn = (g[g.sector == "penalty"].groupby(["race_id", "athlete_id", "k"]).dur.sum().rename("pen_s")
              .reset_index().rename(columns={"k": "bout"}))
        P.append(rg.merge(pn, how="left", on=["race_id", "athlete_id", "bout"]))
        S.append(g[g.sector == "ski"].groupby(["race_id", "athlete_id"]).dur.sum().rename("ski_s").reset_index())
    P = pd.concat(P)
    P["pen_s"] = P.pen_s.fillna(0)
    S = pd.concat(S)
    fin = res[res.status == "FIN"]
    lg = fin.melt(id_vars=["race_id", "athlete_id"], value_vars=mc, var_name="b", value_name="miss")
    lg["bout"] = lg.b.str.extract(r"(\d+)")[0].astype(int)
    P = P.merge(lg[["race_id", "athlete_id", "bout", "miss"]], on=["race_id", "athlete_id", "bout"])
    P["format"] = P.race_id.map(FMT)
    P["position"] = [MT.LAYOUT[f][b - 1] if b <= len(MT.LAYOUT[f]) else None
                     for f, b in zip(P["format"], P.bout)]
    P = P.dropna(subset=["position"])
    S = S.merge(fin[["race_id", "athlete_id", "time_s", "misses_total"]], on=["race_id", "athlete_id"])
    S["format"] = S.race_id.map(FMT)
    S["dist"] = S.race_id.map(DIST)
    return P, S


def check_identity(P, S):
    """ski + range + penalty (+60 s/faute en individuelle) doit valoir time_s."""
    tot = P.groupby(["race_id", "athlete_id"]).agg(r=("range_s", "sum"), p=("pen_s", "sum")).reset_index()
    x = S.merge(tot, on=["race_id", "athlete_id"])
    x["rec"] = x.ski_s + x.r + x.p + np.where(x["format"] == "individual", 60 * x.misses_total, 0)
    x["diff"] = x.rec - x.time_s
    print("=== 0. identité temps : (ski+range+penalty[+60 s/faute]) - time_s, en s ===")
    print(x.groupby("format")["diff"].describe(percentiles=[.05, .5, .95]).round(1)
          [["count", "mean", "5%", "50%", "95%", "min", "max"]])


# ---------- 1. FC ~ vitesse ----------
def prep_loops(verbose=True):
    """Boucles de loops2.parquet, vitesses en log sur 3 fenêtres (l0, l1, l2 = reste de la boucle),
    filtre robuste (MAD par course x boucle) et FC de fin plausible."""
    L = pd.read_parquet(LOOPS).copy()
    L["stage"] = L.race_id.map(STAGE)
    L["vr"] = (60 * L.v2 + L.Lrest * L.v3) / (60 + L.Lrest)          # fenêtre "reste de la boucle"
    L["l0"], L["l1"], L["l2"] = np.log(L.v0), np.log(L.v1), np.log(L.vr)
    n0 = len(L)
    ok = pd.Series(True, index=L.index)
    for c in ["l0", "l1", "l2", "hr_end", "hr_mean", "hr_start"]:
        ok &= keep_mask(L[c], L.rl, k=5.0)
    ok &= L.hr_end <= L.athlete_id.map(ath.hr_max_test_bpm) + 10
    L = L[ok].reset_index(drop=True)
    _say(verbose, f"=== 1. boucles : {n0} -> {len(L)} après filtre robuste ({n0-len(L)} retirées) ===")
    return L


def fit_hr_limits(verbose=True):
    """FC moyenne de ski et plafond empirique (P95 des moyennes par course) par athlète et format.
    Repli sur la référence globale du format si l'athlète a moins de 3 courses dans ce format.
    NB : calculé sur TOUTES les courses, y compris le test de validate_time (n'influence pas le temps)."""
    frames = []
    for fp in sorted(glob.glob(f"{D}/timeseries/R*.parquet")):
        t = pd.read_parquet(fp, columns=["race_id", "athlete_id", "sector", "hr_bpm"])
        t = t[t.sector == "ski"].copy()
        if not t.empty:
            frames.append(t)

    t = pd.concat(frames, ignore_index=True)
    t["format"] = t.race_id.map(FMT)
    t["hr_max"] = t.athlete_id.map(ath.hr_max_test_bpm)
    t = t.dropna(subset=["format", "hr_bpm", "hr_max"])   # NB : pas de filtre 30-220 bpm ici (contrairement à hr_dynamic)
    t["hr_pct"] = t.hr_bpm / t.hr_max

    # Une observation par course et par athlète
    races_hr = (t.groupby(["athlete_id", "format", "race_id"])
                .agg(hr_mean=("hr_bpm", "mean"), hr_pct_mean=("hr_pct", "mean"))
                .reset_index())
    # Statistiques individuelles par format
    individual = (races_hr.groupby(["athlete_id", "format"])
                  .agg(mean_pct=("hr_pct_mean", "mean"),
                       limit_pct=("hr_pct_mean", lambda x: x.quantile(0.95)),
                       n_races=("race_id", "nunique")))
    # Références globales par format (plafond P95, moyenne), pour les historiques insuffisants
    global_fmt = races_hr.groupby("format").hr_pct_mean.quantile(0.95).to_dict()
    global_mean = races_hr.groupby("format").hr_pct_mean.mean().to_dict()

    limits = {}
    for (a, fmt), row in individual.iterrows():
        enough = row.n_races >= 3          # au moins 3 courses pour retenir l'estimation individuelle
        limits[(a, fmt)] = {
            "mean_pct": float(row.mean_pct if enough else global_mean[fmt]),
            "limit_pct": float(row.limit_pct if enough else global_fmt[fmt]),
            "n_races": int(row.n_races),
            "individual": bool(enough),
        }

    if verbose:
        print("\n=== Plafonds empiriques de FC moyenne pendant le ski ===")
        for fmt in sorted(global_fmt):
            print(f"  {fmt:10s}: plafond global P95 = {global_fmt[fmt] * 100:.1f} % FCmax")
        print("\n=== FC moyenne et plafond d'Åkerman ===")
        for fmt in FORMATS:
            v = limits.get((AK, fmt))
            if v:
                print(f"{fmt:10s}: moyenne {v['mean_pct']*100:.1f}% | plafond P95 {v['limit_pct']*100:.1f}% "
                      f"| courses {v['n_races']} | individuel {v['individual']}")
            else:
                print(f"{fmt:10s}: aucune donnée")
    return limits


def fit_hr(L, spec, target="hr_end"):
    """Spec A : effets fixes (course x boucle) + athlète. Spec B : variables centrées par athlète x course.
    Deux passes : on retire les résidus aberrants (trim_resid) puis on réajuste. Renvoie (modèle, nb retirés)."""
    cols = [target, "l0", "l1", "l2", "hr_start"]

    def one(df):
        c = pd.factorize(df.race_id)[0]
        if spec == "A":
            return smf.ols(f"{target} ~ l0 + l1 + l2 + hr_start + C(rl) + C(athlete_id)", df).fit(
                cov_type="cluster", cov_kwds={"groups": c})
        z = (df[cols] - df.groupby("ar")[cols].transform("mean")).assign(rl=df.rl.values)
        return smf.ols(f"{target} ~ l0 + l1 + l2 + hr_start + C(rl) - 1", z).fit(
            cov_type="cluster", cov_kwds={"groups": c})

    m = one(L)
    keep = trim_resid(m)
    m = one(L[keep.values].reset_index(drop=True))
    return m, int((~keep).sum())


def within(df, spec, target="hr_end"):
    """Centrage 'within'. Spec A : course x boucle puis athlète, en deux passes (approximation de l'effet
    fixe double, exacte seulement si le panel est équilibré)."""
    cols = [target, "l0", "l1", "l2", "hr_start"]
    if spec == "B":
        return df[cols] - df.groupby("ar")[cols].transform("mean")
    z = df[cols] - df.groupby("rl")[cols].transform("mean")
    return z - z.groupby(df.athlete_id).transform("mean")


def validate_hr(L):
    tr, te = L[L.stage <= TRAIN_MAX_STAGE], L[L.stage > TRAIN_MAX_STAGE]
    print("\n=== 1b. FC ~ vitesse, hors échantillon (train étapes <=7, test >=8), R² 'within' ===")
    for spec in SPECS:
        m, _ = fit_hr(tr.reset_index(drop=True), spec)
        z = within(te, spec)
        b = m.params
        pred = b["l0"] * z.l0 + b["l1"] * z.l1 + b["l2"] * z.l2 + b["hr_start"] * z.hr_start
        print(f"  spec {spec}: R² within test {1 - ((z.hr_end - pred)**2).sum() / (z.hr_end**2).sum():.3f} | "
              f"RMSE {np.sqrt(((z.hr_end - pred)**2).mean()):.2f} bpm contre {np.sqrt((z.hr_end**2).mean()):.2f} "
              f"(sans vitesse) | n test {len(te)}")


# ---------- 2. temps : ski, passage (range), pénalités ----------
def fit_ski(S, rids, verbose=True):
    """Par format : log(ski_s / dist) ~ athlète + course. 'base' = niveau moyen sur les courses,
    'ath' = effet athlète (référence = 0), 'sd' = écart-type résiduel (forme du jour)."""
    out = {}
    for fmt, g in S.groupby("format"):
        g = g[g.race_id.isin(rids)].copy()
        g["ly"] = np.log(g.ski_s / g.dist)
        n0 = len(g)
        g = g[keep_mask(g.ly, g.race_id, k=5.0).values]
        f = "ly ~ C(athlete_id) + C(race_id)"
        m = smf.ols(f, g).fit()
        g = g[trim_resid(m).values]
        m = smf.ols(f, g).fit()
        a = {k[len("C(athlete_id)[T."):-1]: v for k, v in m.params.items() if k.startswith("C(athlete_id)")}
        rf = [v for k, v in m.params.items() if k.startswith("C(race_id)")]
        out[fmt] = dict(base=m.params["Intercept"] + sum(rf) / g.race_id.nunique(), ath=a,
                        sd=float(m.resid.std()),
                        loop_s=float((g.ski_s / (len(MT.LAYOUT[fmt]) + 1)).mean()), dropped=n0 - len(g))
        _say(verbose, f"  ski {fmt:10s}: SD forme du jour {m.resid.std()*100:.2f} % | "
                      f"boucle ~{out[fmt]['loop_s']:.0f} s | retirés {n0-len(g)}/{n0}")
    return out


def fit_range_pen(P, rids, verbose=True):
    """Temps au pas de tir (médianes) et pénalités (hors individuelle : pa s par passage pénalisé + pb s/faute).
    Teste aussi si le setup s'ajoute 1 pour 1 au temps de passage (pente affichée, SETUP_SLOPE non estimé)."""
    P = P[P.race_id.isin(rids)].copy()
    n0 = len(P)
    P = P[keep_mask(P.range_s, P["format"] + "_" + P.bout.astype(str), k=5.0).values]
    med = P.groupby(["athlete_id", "format", "position"]).range_s.median().to_dict()
    med_f = P.groupby(["format", "position"]).range_s.median().to_dict()
    pen = {}
    for fmt, g in P[P["format"] != "individual"].groupby("format"):
        g = g[keep_mask(g.pen_s, g.miss, k=6.0).values].assign(anyp=lambda d: (d.miss > 0).astype(float))
        m = smf.ols("pen_s ~ anyp + miss", g).fit()
        pen[fmt] = (float(m.params["anyp"]), float(m.params["miss"]))
        _say(verbose, f"  pénalité {fmt:10s}: {m.params['anyp']:.1f} s par passage pénalisé + "
                      f"{m.params['miss']:.1f} s/faute (SE {m.bse['anyp']:.1f}/{m.bse['miss']:.1f}) "
                      f"| ancienne approximation 4 + 17,1")
    # le setup s'ajoute-t-il 1 pour 1 au temps de passage ?
    sf = pd.read_parquet(MT.FEATURES)
    su = sf.groupby(["race_id", "athlete_id", "bout"]).setup_s.mean().rename("setup").reset_index()
    x = P.merge(su, on=["race_id", "athlete_id", "bout"]).dropna(subset=["setup"])
    x = x[keep_mask(x.setup, x["format"] + "_" + x.bout.astype(str), k=5.0).values]
    m = smf.ols("range_s ~ setup + C(athlete_id) + C(race_id)", x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(x.race_id)[0]})
    _say(verbose, f"  range_s ~ setup (FE athlète+course): pente {m.params['setup']:.2f} (SE {m.bse['setup']:.2f}) "
                  f"-> hypothèse 'setup s'ajoute 1 pour 1' : {SETUP_SLOPE}")
    _say(verbose, f"  passages : {n0} -> {len(P)}")
    return dict(med=med, med_f=med_f, pen=pen)


def _hr_coefs(m):
    """Coefficients et erreurs-types (l0, l1, l2) d'un modèle FC ~ vitesse."""
    d = {k: float(m.params[k]) for k in ["l0", "l1", "l2", "hr_start"]}
    d.update({k + "_se": float(m.bse[k]) for k in ["l0", "l1", "l2"]})
    return d


def build(rids=None, tir=None, verbose=True):
    """Estime toutes les briques sur les courses rids (toutes par défaut) ; renvoie le dictionnaire M."""
    rids = list(rids) if rids is not None else list(races.race_id)
    P, S = tables()
    if tir is None:
        d = MT.load_data()
        m, mu = MT.fit(d)
        tir = MT.to_dict(m, mu)
    _say(verbose, "\n=== 2. modèles de temps ===")
    M = dict(tir=tir, ski=fit_ski(S, rids, verbose), **fit_range_pen(P, rids, verbose))
    L = prep_loops(verbose)
    L = L[L.race_id.isin(rids)].reset_index(drop=True)
    M["hr"], M["hr_mean"] = {}, {}
    for spec in SPECS:
        m, nd = fit_hr(L, spec, target="hr_end")
        mm, ndm = fit_hr(L, spec, target="hr_mean")
        M["hr"][spec], M["hr_mean"][spec] = _hr_coefs(m), _hr_coefs(mm)
        if verbose:
            print(f"  FC end spec {spec}: " + " | ".join(f"{k} {m.params[k]:.1f} (SE {m.bse[k]:.1f})" for k in ["l0", "l1", "l2"])
                  + f" | hr_start {m.params['hr_start']:.2f} | résidus retirés {nd}")
            print(f"  FC mean spec {spec}: " + " | ".join(f"{k} {mm.params[k]:.1f} (SE {mm.bse[k]:.1f})" for k in ["l0", "l1", "l2"])
                  + f" | hr_start {mm.params['hr_start']:.2f} | résidus retirés {ndm}")
    M["hr_limits"] = fit_hr_limits(verbose)
    return M


# ---------- 3. temps de course attendu ----------
def course_time(M, a, fmt, wind, x=(0.0, 0.0, 0.0), ds=0.0, spec="A", dist_km=None, n_mc=0, seed=0):
    """x = gains de log-vitesse (0.10 = +10 %) sur (60 dernières s, 60-120 s, reste), répétés à l'identique
    sur les nb+1 boucles ; ds = Δ setup par passage (s). Renvoie temps, fautes attendues, etc.
    (ou, si n_mc > 0, des tableaux Monte-Carlo : temps et fautes).

    Hypothèses : toutes les boucles identiques (la dernière gagne du temps mais n'a pas de tir) ; hr_start tenu
    fixe (pas d'accumulation d'une boucle à l'autre) ; temps de ski = niveau moyen des courses (pas de
    correction de profil / altitude) -> fiable pour des DIFFERENCES entre stratégies, pas en absolu ;
    Monte-Carlo = tirs binomiaux + forme du jour, SANS incertitude sur les paramètres."""
    tir, b, bm, sk = M["tir"], M["hr"][spec], M["hr_mean"][spec], M["ski"][fmt]
    mu = tir["mu"]
    lay = MT.LAYOUT[fmt]
    nb = len(lay)
    n_loops = nb + 1
    dist = dist_km or DIST_FINAL[fmt]
    hr_max = ath.hr_max_test_bpm[a]
    ski0 = dist * np.exp(sk["base"] + sk["ath"].get(a, 0.0))   # athlète de référence : effet 0 (inconnu aussi : 0)
    Lr = sk["loop_s"] - 120
    gain = n_loops * (60 * (1 - np.exp(-x[0])) + 60 * (1 - np.exp(-x[1])) + Lr * (1 - np.exp(-x[2])))
    dhr_end = b["l0"] * x[0] + b["l1"] * x[1] + b["l2"] * x[2]               # bpm en fin de boucle (tir)
    dhr_mean = bm["l0"] * x[0] + bm["l1"] * x[1] + bm["l2"] * x[2]            # bpm FC moyenne de boucle (ski)
    lim = M["hr_limits"][(a, fmt)]                                            # KeyError si athlète sans course dans ce format
    hr_ski_mean_pct = lim["mean_pct"] + dhr_mean / hr_max
    hr_ski_ok = hr_ski_mean_pct <= lim["limit_pct"]
    # rampe au fil des passages de tir (max +HR_BOUT_SLOPE au dernier tir)
    p = np.array([
        MT.predict_hit(
            tir, a, pos, k + 1, fmt, wind, mu["setup_s"][a] + ds,
            mu["hr_pre_pct"][a] + (dhr_end * (1.0 + HR_BOUT_SLOPE * ((k + 1) / nb))) / hr_max
        )
        for k, pos in enumerate(lay)
    ])
    rng_s = sum(M["med"].get((a, fmt, pos), M["med_f"][(fmt, pos)]) for pos in lay) + SETUP_SLOPE * ds * nb

    def pen(m):                                                           # m = nb de fautes (scalaire ou tableau)
        if fmt == "individual":
            return 60.0 * m
        pa, pb = M["pen"][fmt]
        return (m > 0) * pa + pb * m

    n_shots = MT.SHOTS_PER_BOUT
    if n_mc == 0:
        ef = n_shots * (1 - p)                                            # fautes attendues par passage
        if fmt == "individual":
            pe = 60 * ef.sum()
        else:
            pa, pb = M["pen"][fmt]
            pe = pa * (1 - p**n_shots).sum() + pb * ef.sum()              # P(au moins une faute) = 1 - p^5
        return dict(time=ski0 - gain + rng_s + pe, ski=ski0 - gain, range=rng_s, pen=pe,
                    fautes=ef.sum(), p=p, hr_ski_mean_pct=hr_ski_mean_pct,
                    hr_ski_limit_pct=lim["limit_pct"], hr_ski_ok=hr_ski_ok)
    r = np.random.default_rng(seed)
    m = r.binomial(n_shots, 1 - p, size=(n_mc, nb))
    pe = pen(m).sum(1) if fmt == "individual" else sum(pen(m[:, k]) for k in range(nb))
    ski = (ski0 - gain) * np.exp(sk["sd"] * r.standard_normal(n_mc))
    return dict(time=ski + rng_s + pe, fautes=m.sum(1))


# ---------- 4. validation du temps (hors échantillon) ----------
def validate_time():
    rtr = [r for r in races.race_id if STAGE[r] <= TRAIN_MAX_STAGE]
    rte = [r for r in races.race_id if STAGE[r] > TRAIN_MAX_STAGE]
    d = MT.load_data()
    m, mu = MT.fit(d[d.stage <= TRAIN_MAX_STAGE])
    tir = MT.to_dict(m, mu)
    Mt = build(rtr, tir, verbose=False)
    f = res[res.status == "FIN"].assign(format=lambda x: x.race_id.map(FMT))
    rows = []
    for r in f[f.race_id.isin(rte)].itertuples():
        if r.athlete_id in tir["mu"]["setup_s"] and r.athlete_id in Mt["ski"][r.format]["ath"]:
            rows.append((r.race_id, r.athlete_id, r.format, r.time_s,
                         course_time(Mt, r.athlete_id, r.format, WIND[r.race_id], dist_km=DIST[r.race_id])["time"]))
    v = pd.DataFrame(rows, columns=["race_id", "athlete_id", "format", "act", "mod"])
    ftr = f[f.race_id.isin(rtr)].copy()
    ftr["dev"] = ftr.time_s - ftr.groupby("race_id").time_s.transform("mean")
    base = ftr.groupby(["athlete_id", "format"]).dev.mean().rename("base").reset_index()
    v = v.merge(base, on=["athlete_id", "format"], how="left").dropna()
    for c in ["act", "mod"]:
        v[c] = v[c] - v.groupby("race_id")[c].transform("mean")           # on retire le niveau de course
    print("\n=== 4. temps de course hors échantillon (train étapes <=7, test >=8), écarts à la moyenne de la course, en s ===")
    print(f"  n = {len(v)} | RMSE modèle {np.sqrt(((v.act - v['mod'])**2).mean()):.0f} | RMSE moyenne historique athlète "
          f"{np.sqrt(((v.act - v.base)**2).mean()):.0f} | SD des temps {v.act.std():.0f}")
    for fmt, g in v.groupby("format"):
        print(f"  {fmt:10s} RMSE modèle {np.sqrt(((g.act-g['mod'])**2).mean()):6.0f} | "
              f"baseline {np.sqrt(((g.act-g['base'])**2).mean()):6.0f} | corr {g.act.corr(g['mod']):.2f}")


# ---------- main ----------
def main():
    sf = pd.read_parquet(MT.FEATURES)
    print("=== données de tir (aucun filtre dans modele_tir.py) ===")
    print("setup_s quantiles 0/1/50/99/100 % :", sf.setup_s.quantile([0, .01, .5, .99, 1]).round(1).tolist())
    print("hr_pre_pct quantiles 0/1/50/99/100 % :", sf.hr_pre_pct.quantile([0, .01, .5, .99, 1]).round(3).tolist())
    print("hr_pre_pct > 1.05 :", int((sf.hr_pre_pct > 1.05).sum()), "| < 0.5 :", int((sf.hr_pre_pct < 0.5).sum()))
    P, S = tables()
    check_identity(P, S)
    L = prep_loops()
    validate_hr(L)
    M = build()
    validate_time()
    print("\n=== 5. Åkerman, temps attendu (vents prévus), spec A / spec B pour le levier ===")
    for fmt in FORMATS:
        w = WIND_FINAL[fmt]
        b0 = course_time(M, AK, fmt, w)
        line = (f"{fmt:10s} base {b0['time']:6.0f} s (ski {b0['ski']:.0f}, range {b0['range']:.0f}, "
                f"pen {b0['pen']:.0f}, {b0['fautes']:.2f} fautes)")
        for spec in SPECS:
            c = course_time(M, AK, fmt, w, x=(0.10, 0, 0), ds=-3, spec=spec)
            line += (f" | {spec}: +10 % fin de boucle, setup -3 s : {c['time']-b0['time']:+.1f} s, "
                     f"{c['fautes']-b0['fautes']:+.2f} fautes")
        print(line)
    mcr = course_time(M, AK, "sprint", WIND_FINAL["sprint"], n_mc=5000)
    print(f"MC sprint base : SD du temps {mcr['time'].std():.0f} s | fautes moy {mcr['fautes'].mean():.2f}")


if __name__ == "__main__":
    main()