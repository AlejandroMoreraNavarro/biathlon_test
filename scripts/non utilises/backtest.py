import pandas as pd, numpy as np, json, sys
import statsmodels.formula.api as smf

D = "candidate/data"; AK = "ATH426"; S = 3000; SPLIT = 28
rng = np.random.default_rng(7)
res = pd.read_csv(f"{D}/results.csv"); races = pd.read_csv(f"{D}/races.csv")
std = pd.read_csv(f"{D}/standings_before_final.csv").sort_values("rank")
fw = json.load(open(f"{D}/final_week.json"))
ids = std.athlete_id.tolist(); N = len(ids); iak = ids.index(AK); ix = {a: i for i, a in enumerate(ids)}
PT = np.zeros(N + 1); PT[:40] = fw["rules"]["points_by_rank"]
rk = lambda t: t.argsort(1).argsort(1)

mc = [c for c in res.columns if c.startswith("misses_bout")]
res[mc] = res[mc].fillna(0)
res["rn"] = res.race_id.str[1:].astype(int)
res = res.merge(races[["race_id", "format", "station_wind_ms"]], on="race_id")
res = res[res.athlete_id.isin(ids)]
fin = res[res.status == "FIN"].copy()
pen_h = sum((4 + 17.1 * fin[c]) * (fin[c] > 0) for c in mc)
fin["ski_s"] = np.where(fin.format == "individual", fin.time_s - 60 * fin.misses_total, fin.time_s - pen_h)
fin["ly"] = np.log(fin.ski_s)
fin["rel"] = fin.ly - fin.groupby("race_id").ly.transform("mean")
fin["stage"] = (fin.rn - 1) // 4
print("courses par étape et format (attendu: 1 partout):")
print(fin.drop_duplicates("race_id").groupby(["stage", "format"]).size().unstack().fillna(0).astype(int).T.to_string())

# ---------- ajustement sur R1..SPLIT ----------
train = fin[fin.rn <= SPLIT]
test = fin[fin.rn > SPLIT]
SKI = {}
for fmt, g in train.groupby("format"):
    a = g.groupby("athlete_id").rel.mean().reindex(ids)
    n = g.groupby("athlete_id").size().reindex(ids).fillna(0).clip(lower=1)
    r = g.rel - g.athlete_id.map(a)
    sd = np.sqrt((r**2).sum() / (len(g) - g.athlete_id.nunique() - g.race_id.nunique() + 1))
    SKI[fmt] = dict(a=a.fillna(0).values, se=(sd / np.sqrt(n)).values, sd=sd, T0=g.ski_s.median())

SHRINK = len(sys.argv) > 1 and sys.argv[1] == "shrink"
if SHRINK:
    for v in SKI.values():
        a_, se_ = v["a"], v["se"]
        mu = a_.mean(); tau2 = max(a_.var() - (se_**2).mean(), 1e-8)
        B = tau2 / (tau2 + se_**2)
        v["a"] = mu + B * (a_ - mu); v["se"] = np.sqrt(B) * se_
print("SHRINK =", SHRINK)

df = pd.read_parquet("shots_features.parquet")
df["rn"] = df.race_id.str[1:].astype(int)
d = df[df.rn <= SPLIT].dropna(subset=["setup_s", "hr_pre_pct"]).copy()
d["setup_c"] = d.setup_s - d.groupby("athlete_id").setup_s.transform("mean")
d["hr_c"] = d.hr_pre_pct - d.groupby("athlete_id").hr_pre_pct.transform("mean")
d["hr_grp"] = d.groupby(["race_id", "bout"]).hr_c.transform("mean")
d["hr_rel"] = d.hr_c - d.hr_grp
WBAR = d.station_wind_ms.mean()
d["wc"] = d.station_wind_ms - WBAR
m = smf.logit("hit ~ 0 + C(athlete_id) + C(position) + bout + setup_c + hr_grp + hr_rel"
              " + C(athlete_id):wc", d).fit(disp=0, maxiter=200)

def shrink(keys):
    est = m.params.reindex(keys); se = m.bse.reindex(keys)
    mu = est.mean(); est = est.fillna(mu).values; se = se.fillna(se.max()).values
    tau2 = max(est.var() - (se**2).mean(), 1e-6); B = tau2 / (tau2 + se**2)
    return mu + B * (est - mu), np.sqrt(B) * se

A_SH, A_SD = shrink([f"C(athlete_id)[{a}]" for a in ids])
BW_SH, BW_SD = shrink([f"C(athlete_id)[{a}]:wc" for a in ids])
bpos, bb = m.params["C(position)[T.standing]"], m.params["bout"]
LAY = {"individual": [0, 1, 0, 1], "sprint": [0, 1], "pursuit": [0, 0, 1, 1], "mass_start": [0, 0, 1, 1]}

# ---------- simulation d'UNE course test ----------
def get_off(stage):
    sp = fin[(fin.format == "sprint") & (fin.stage == stage)]
    off = np.full(N, np.nan)
    for a, t in zip(sp.athlete_id, sp.time_s - sp.time_s.min()):
        off[ix[a]] = t
    return np.where(np.isnan(off), np.nanmax(off), off)

def sim_race(r, fmt, off=None):
    part = np.zeros(N, bool); part[[ix[a] for a in r.athlete_id]] = True
    w = r.station_wind_ms.iloc[0]
    a_sh = A_SH + A_SD * rng.standard_normal((S, N))
    bw = BW_SH + BW_SD * rng.standard_normal((S, N))
    sk = SKI[fmt]["a"] + SKI[fmt]["se"] * rng.standard_normal((S, N))
    pen = np.zeros((S, N)); miss = np.zeros((S, N))
    for b, st in enumerate(LAY[fmt]):
        p = 1 / (1 + np.exp(-(a_sh + bpos * st + bb * (b + 1) + bw * (w - WBAR))))
        mm = (rng.random((S, N, 5)) > p[:, :, None]).sum(2)
        miss += mm; pen += np.where(mm > 0, 4 + 17.1 * mm, 0)
    t = SKI[fmt]["T0"] * np.exp(sk + SKI[fmt]["sd"] * rng.standard_normal((S, N)))
    t = t + (60 * miss if fmt == "individual" else pen)
    if off is not None:
        t = t + off
    t = np.where(part, t, np.inf)
    return PT[np.minimum(rk(t), N)], part

# ---------- boucle sur les courses test ----------
base_tab = train.groupby(["athlete_id", "format"]).points.mean()
rows = []
print("\nReconstruction des points réels depuis les temps (taux d'accord) + vent:")
for rid, r in test.groupby("race_id"):
    fmt = r.format.iloc[0]; stage = r.stage.iloc[0]
    off = get_off(stage) if fmt == "pursuit" else None
    t = r.set_index("athlete_id").time_s
    pts_real = r.set_index("athlete_id").points
    def match(tt):
        rank = tt.rank(method="first").astype(int).values - 1
        return (PT[np.minimum(rank, N)] == pts_real.reindex(tt.index).values).mean()
    msg = f"  {rid} {fmt:10s} vent {r.station_wind_ms.iloc[0]:.1f} | accord {match(t):.2f}"
    if off is not None:
        msg += f" (sans écart) | {match(t + pd.Series({a: off[ix[a]] for a in t.index})):.2f} (avec écart)"
    print(msg)
    P, part = sim_race(r, fmt, off)
    act = r.set_index("athlete_id").points
    for a in r.athlete_id:
        i = ix[a]; y = act[a]
        pit = (P[:, i] < y).mean() + rng.random() * (P[:, i] == y).mean()
        rows.append(dict(race=rid, fmt=fmt, ath=a, sim=P[:, i].mean(), act=y, pit=pit,
                         base=base_tab.get((a, fmt), np.nan)))
out = pd.DataFrame(rows)
out["base"] = out.base.fillna(out.groupby("fmt").base.transform("mean"))

# ---------- métriques ----------
print(f"\nBacktest R{SPLIT+1}-R36 : {out.race.nunique()} courses, {len(out)} lignes athlète-course")
print("(PIT attendu: moyenne 0.50, SD 0.29, part dans [0.1,0.9] = 0.80)")
print(f"{'format':11s}{'n':>5s}{'biais':>8s}{'corr':>6s}{'pente':>7s}{'RMSE sim':>9s}{'RMSE base':>10s}{'PITmoy':>8s}{'PITsd':>7s}{'in80':>6s}")
for fmt, g in list(out.groupby("fmt")) + [("TOUS", out)]:
    sl = np.polyfit(g.sim, g.act, 1)[0]
    print(f"{fmt:11s}{len(g):5d}{(g.sim - g.act).mean():+8.2f}{g.sim.corr(g.act):6.2f}{sl:7.2f}"
          f"{np.sqrt(((g.sim - g.act)**2).mean()):9.2f}{np.sqrt(((g.base - g.act)**2).mean()):10.2f}"
          f"{g.pit.mean():8.2f}{g.pit.std():7.2f}{((g.pit > .1) & (g.pit < .9)).mean():6.2f}")

tot_tr = train.groupby("athlete_id").points.sum().reindex(ids).fillna(0)
top7 = tot_tr.sort_values(ascending=False).index[:7]
print("\nBiais (sim - réel) par groupe, points/course:")
print(f"  top 7 sur R1-R{SPLIT}: {(out[out.ath.isin(top7)].sim - out[out.ath.isin(top7)].act).mean():+.2f}"
      f" | autres: {(out[~out.ath.isin(top7)].sim - out[~out.ath.isin(top7)].act).mean():+.2f}")

a = out[out.ath == AK]
print(f"\nÅkerman (test): sim total {a.sim.sum():.0f} | réel {a.act.sum():.0f}")
print(a[["race", "fmt", "sim", "act", "pit"]].round(2).to_string(index=False))

# ---------- DRIFT : pente de forme de ski par athlète (log-temps relatif ~ n° de course) ----------
rows_ = []
for a_id, g in fin.groupby("athlete_id"):
    x = g.rn - g.rn.mean(); y = g.rel - g.rel.mean()
    b = (x * y).sum() / (x**2).sum()
    se_b = np.sqrt(((y - b * x) ** 2).sum() / (len(g) - 2) / (x**2).sum())
    rows_.append((a_id, b, se_b))
dr = pd.DataFrame(rows_, columns=["a", "b", "se"]).set_index("a")
print(f"\nDRIFT ski : SD des pentes {dr.b.std():.5f} | SE moyenne {dr.se.mean():.5f} | ratio {dr.b.std()/dr.se.mean():.2f}")
print(f"  Åkerman : pente {dr.loc[AK,'b']:+.5f}/course (SE {dr.loc[AK,'se']:.5f}), z {dr.loc[AK,'b']/dr.loc[AK,'se']:+.1f}, "
      f"soit {100*36*dr.loc[AK,'b']:+.2f} % de temps sur 36 courses")