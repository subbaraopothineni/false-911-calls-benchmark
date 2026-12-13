"""Stage 2: tune each system on training persons (4-fold person-level CV),
evaluate on held-out persons, and run the sensitivity analyses."""
import os, sys, json, itertools, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from detect import run, WINDOW
from simulate import PRE, POST, SCENARIOS

ROOT = os.path.join(os.environ.get("BENCH_DATA", "/home/user/data"), "bigideas"); WORK = os.environ.get("BENCH_WORK", "/home/user/study/work")
CAL_ROWS = 86400
BUDGET = 46.0                      # false 911 calls per 1,000 user-years (published pulse-loss figure)
P_UNC_20 = (3.2, 796.8)          # Beta for "not cancelled within 20 s": mean 0.4%, about 0.08 to 0.9% (Hup et al. 2026: 99.6% cancelled, 95% CI 99.2-99.9)
KEYS = ["per", "amp", "mot", "temp", "eda"]
SIDS = [f"{k:03d}" for k in range(1, 17)]

GRID = {
    "a":  dict(tp=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], D=[10, 15, 20, 30, 45, 60]),
    "b":  dict(tp=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], ta=[3, 5, 10, 20, 40], tm=[0.3, 0.5, 1.0, 2.0], D=[10, 15, 20, 30, 45, 60]),
    "P1": dict(tp=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], ta=[0.1, 0.2, 0.3, 0.5], tm=[0.3, 0.5, 1.0, 2.0], D=[10, 15, 20, 30, 45, 60]),
    "P2": dict(tp=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], ta=[0.1, 0.2, 0.3, 0.5], tm=[0.3, 0.5, 1.0, 2.0], D=[10, 15, 20, 30, 45, 60], tmargin=[1.0, 2.0, 3.0]),
}
# systems: name -> (detector family, user-cancel window, automatic re-check)
SYSTEMS = {"a": ("a", False, False), "b": ("b", False, False), "c": ("b", True, False),
           "P1W": ("P1", True, False), "P2W": ("P2", True, False), "P": ("P2", True, True)}

def configs(fam):
    g = GRID[fam]; ks = list(g)
    for vals in itertools.product(*[g[k] for k in ks]):
        yield dict(zip(ks, vals), sys=fam)

def load(sid, meta):
    g = dict(np.load(os.path.join(ROOT, sid, "grid.npz")))
    F = {k: g[k][CAL_ROWS:] for k in KEYS}
    t = int(g["t_start"]) + CAL_ROWS + np.arange(len(F["per"]))
    night = np.isin((t // 3600) % 24, meta["night"])
    s = dict(np.load(os.path.join(WORK, f"sim_{sid}.npz")))
    return F, night, s

def dropout(F, q, rng, burst=5):
    if q <= 0:
        return F
    n = len(F["per"]); m = np.zeros(n, bool)
    starts = rng.choice(n, size=int(q * n / burst), replace=False)
    for k in range(burst):
        m[np.minimum(starts + k, n - 1)] = True
    return {k: np.where(m, np.nan, v) for k, v in F.items()}

def eval_bg(F, night, cfg, base, window, auto):
    c = dict(cfg, auto=auto)
    ta, ac = run(F, c, base)
    reach = ~ac
    return dict(alarms=int(len(ta)), reach=int(reach.sum()), reach_night=int((reach & night[ta]).sum()) if len(ta) else 0)

def eval_arrest(X, cfg, base, window, auto):
    """X: (n, 5, PRE+POST). Returns per-onset latency in s (nan = missed)."""
    c = dict(cfg, auto=auto); lat = np.full(len(X), np.nan)
    for i in range(len(X)):
        F = {k: X[i, j] for j, k in enumerate(KEYS)}
        ta, ac = run(F, c, base)
        call = ta + (WINDOW if window else 0)
        ok = (~ac) & (call >= PRE) & (call < PRE + POST)
        if ok.any():
            lat[i] = call[ok][0] - PRE
    return lat

def false_rate(reach_sum, years, window):
    p = P_UNC_20[0] / sum(P_UNC_20) if window else 1.0
    return 1000 * reach_sum * p / years
