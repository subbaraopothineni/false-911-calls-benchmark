"""Stage 2b: choose each system's settings on training persons only, evaluate on
held-out persons, then run the sensitivity analyses. Writes results.json and figures."""
import os, sys, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from experiment import *
from detect import baseline
from scipy.stats import chi2, beta

META = json.load(open(os.path.join(WORK, "persons.json")))
SW = {sid: pickle.load(open(os.path.join(WORK, f"sweep_{sid}.pkl"), "rb")) for sid in SIDS}
YEARS = {sid: META[sid]["eval_hours"] / 8760 for sid in SIDS}
rng0 = np.random.default_rng(0)
perm = list(rng0.permutation(SIDS)); FOLDS = [perm[i::4] for i in range(4)]

def stats(sid, sysname, j):
    fam, window, auto = SYSTEMS[sysname]; r = SW[sid][fam][j]
    if auto:
        reach, night, lat = r["reach_auto"], r["reach_night_auto"], r["lat_auto"]
    else:
        reach, night = r["alarms"], r["reach_night"]
        lat = r["lat"] + (WINDOW if window else 0)
        lat = np.where(lat < POST, lat, np.nan)
    return dict(alarms=r["alarms"], reach=reach, reach_night=night, lat=lat)

def select(sysname, train):
    fam, window, auto = SYSTEMS[sysname]; n = len(SW[train[0]][fam]); best = None
    yrs = sum(YEARS[s] for s in train)
    for j in range(n):
        st = [stats(s, sysname, j) for s in train]
        rate = false_rate(sum(x["reach"] for x in st), yrs, window)
        lat = np.concatenate([x["lat"] for x in st]); sens = np.isfinite(lat).mean()
        med = np.nanmedian(lat) if np.isfinite(lat).any() else 1e9
        key = (rate <= BUDGET, sens if rate <= BUDGET else -rate, -rate, -med)
        if best is None or key > best[0]:
            best = (key, j, dict(rate=rate, sens=sens, med=med))
    return best[1], best[2]

def poisson_ci(k, alpha=0.05):
    lo = 0.0 if k == 0 else chi2.ppf(alpha / 2, 2 * k) / 2
    hi = chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo, hi

def boot(per_person, window, n=10000, seed=1):
    """per_person: list of (reach, years, latencies). Person bootstrap crossed with cancel uncertainty."""
    rng = np.random.default_rng(seed); k = len(per_person); rates, sens, meds = [], [], []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        reach = sum(per_person[i][0] for i in idx); yrs = sum(per_person[i][1] for i in idx)
        p = rng.beta(*P_UNC_20) if window else 1.0
        rates.append(1000 * reach * p / yrs)
        lat = np.concatenate([per_person[i][2] for i in idx]); sens.append(np.isfinite(lat).mean())
        meds.append(np.nanmedian(lat) if np.isfinite(lat).any() else np.nan)
    q = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return q(rates), q(sens), q(meds)

def main():
    res = {"folds": FOLDS, "systems": {}}
    chosen = {}
    for S in SYSTEMS:
        fam, window, auto = SYSTEMS[S]
        rows, pp = [], []
        for f, test in enumerate(FOLDS):
            train = [s for s in SIDS if s not in test]
            j, tr = select(S, train); chosen[(S, f)] = j
            for s in test:
                st = stats(s, S, j)
                rows.append(dict(sid=s, fold=f, cfg=SW[s][fam][j]["cfg"], train=tr, alarms=st["alarms"], reach=st["reach"],
                                 reach_night=st["reach_night"], years=YEARS[s], detected=int(np.isfinite(st["lat"]).sum()),
                                 n=int(len(st["lat"])), lat=st["lat"].tolist()))
                pp.append((st["reach"], YEARS[s], st["lat"]))
        yrs = sum(r["years"] for r in rows); A = sum(r["alarms"] for r in rows); R = sum(r["reach"] for r in rows)
        lat = np.concatenate([np.array(r["lat"]) for r in rows])
        ci_rate, ci_sens, ci_med = boot(pp, window)
        res["systems"][S] = dict(
            user_years=yrs, user_days=yrs * 365.25, detector_alarms=A, alarms_reaching_user=R,
            detector_alarms_per_user_day=A / (yrs * 365.25), detector_alarms_ci=[c / (yrs * 365.25) for c in poisson_ci(A)],
            reach_per_user_year=R / yrs, reach_ci_per_user_year=[c / yrs for c in poisson_ci(R)],
            false_911_per_1000_user_years=false_rate(R, yrs, window), false_911_ci=ci_rate,
            false_911_upper_exact=1000 * poisson_ci(R)[1] / yrs * (beta.ppf(0.975, *P_UNC_20) if window else 1.0),
            sensitivity=float(np.isfinite(lat).mean()), sensitivity_ci=ci_sens,
            latency_median=float(np.nanmedian(lat)), latency_iqr=[float(np.nanpercentile(lat, 25)), float(np.nanpercentile(lat, 75))],
            latency_median_ci=ci_med, per_person=[{k: v for k, v in r.items() if k != "lat"} for r in rows])
        print(S, {k: v for k, v in res["systems"][S].items() if k != "per_person"}, flush=True)

    # --- sensitivity analyses on held-out persons with the settings chosen above ---
    sens_scn = {}
    for S in SYSTEMS:
        fam, window, auto = SYSTEMS[S]; out = {}
        for scn in SCENARIOS:
            lats = []
            for f, test in enumerate(FOLDS):
                for s in test:
                    sim = np.load(os.path.join(WORK, f"sim_{s}.npz"))
                    cfg = SW[s][fam][chosen[(S, f)]]["cfg"]
                    lats.append(eval_arrest(sim[scn], cfg, META[s], window, auto))
            lat = np.concatenate(lats)
            out[scn] = dict(sensitivity=float(np.isfinite(lat).mean()), latency_median=float(np.nanmedian(lat)) if np.isfinite(lat).any() else None)
        sens_scn[S] = out
    res["scenarios"] = sens_scn

    # user-cancel and night sweep (false 911 per 1,000 user-years)
    sweep = {}
    for S in ("c", "P1W", "P2W", "P"):
        st = res["systems"][S]; yrs = st["user_years"]
        R = st["alarms_reaching_user"]; Rn = sum(r["reach_night"] for r in st["per_person"])
        d = {}
        for succ in (0.80, 0.90, 0.95, 0.983, 0.996):
            for fac in (1, 5, 25):
                p = 1 - succ; pn = min(1.0, fac * p)
                d[f"cancel{succ}_night{fac}"] = 1000 * ((R - Rn) * p + Rn * pn) / yrs
        sweep[S] = d
    res["cancel_sweep"] = sweep

    # sensor dropout sweep (background and default arrests recomputed)
    drop = {}
    for S in ("c", "P"):
        fam, window, auto = SYSTEMS[S]; d = {}
        for q in (0.0, 0.1, 0.2, 0.3):
            R = 0; lats = []; yrs = 0
            for f, test in enumerate(FOLDS):
                for s in test:
                    rng = np.random.default_rng(int(s) * 7 + int(q * 100))
                    F, night, sim = load(s, META[s]); cfg = SW[s][fam][chosen[(S, f)]]["cfg"]
                    bg = eval_bg(dropout(F, q, rng), night, cfg, META[s], window, auto)
                    R += bg["reach"]; yrs += YEARS[s]
                    X = sim["default"].copy()
                    if q > 0:
                        for i in range(len(X)):
                            m = np.zeros(X.shape[2], bool); st0 = rng.choice(X.shape[2], int(q * X.shape[2] / 5), replace=False)
                            for k in range(5): m[np.minimum(st0 + k, X.shape[2] - 1)] = True
                            X[i, :, m] = np.nan
                    lats.append(eval_arrest(X, cfg, META[s], window, auto))
            lat = np.concatenate(lats)
            d[str(q)] = dict(false_911_per_1000_user_years=false_rate(R, yrs, window), alarms_reaching_user=R,
                             sensitivity=float(np.isfinite(lat).mean()), latency_median=float(np.nanmedian(lat)))
        drop[S] = d
    res["dropout_sweep"] = drop

    # personal baseline length (P only): 6, 12, 24 h of calibration, same evaluation period
    cal = {}
    fam, window, auto = SYSTEMS["P"]
    for hrs in (6, 12, 24):
        R = 0; lats = []; yrs = 0; skipped = []
        for f, test in enumerate(FOLDS):
            for s in test:
                g = dict(np.load(os.path.join(ROOT, s, "grid.npz")))
                try:
                    b = dict(META[s], **baseline(g, hrs * 3600))
                except ValueError:
                    skipped.append(s); continue
                F, night, sim = load(s, META[s]); cfg = SW[s][fam][chosen[("P", f)]]["cfg"]
                R += eval_bg(F, night, cfg, b, window, auto)["reach"]; yrs += YEARS[s]
                lats.append(eval_arrest(sim["default"], cfg, b, window, auto))
        lat = np.concatenate(lats)
        cal[str(hrs)] = dict(false_911_per_1000_user_years=false_rate(R, yrs, window), alarms_reaching_user=R,
                             sensitivity=float(np.isfinite(lat).mean()), skipped=skipped)
    res["calibration_sweep"] = cal
    json.dump(res, open(os.path.join(WORK, "results.json"), "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("scenarios", "cancel_sweep", "dropout_sweep", "calibration_sweep")}, indent=1, default=float))

if __name__ == "__main__":
    main()
