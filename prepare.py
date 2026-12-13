"""Stage 1: feature grids, personal baselines, night hours and simulated arrests for every person."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from build_grid import build
from simulate import run_person
from detect import baseline

ROOT = os.path.join(os.environ.get("BENCH_DATA", "/home/user/data"), "bigideas"); OUT = os.environ.get("BENCH_WORK", "/home/user/study/work")
CAL_ROWS = 86400          # first 24 h: personal baseline only, never evaluated
N_ONSETS = 100
os.makedirs(OUT, exist_ok=True)

def night_hours(g):
    t = int(g["t_start"]) + np.arange(len(g["mot"])); hr = (t // 3600) % 24
    med = np.array([np.nanmedian(np.where(hr == h, g["mot"], np.nan)) for h in range(24)])
    s = [np.nanmean(med[[(h + i) % 24 for i in range(6)]]) for h in range(24)]
    h0 = int(np.nanargmin(s)); return [(h0 + i) % 24 for i in range(6)]

meta = {}
for i, sid in enumerate([f"{k:03d}" for k in range(1, 17)]):
    d = os.path.join(ROOT, sid)
    if not os.path.exists(os.path.join(d, "grid.npz")):
        np.savez(os.path.join(d, "grid.npz"), **build(d))
    g = dict(np.load(os.path.join(d, "grid.npz")))
    base = baseline(g, CAL_ROWS)
    sims = run_person(d, sid, CAL_ROWS, N_ONSETS, seed=1000 + i)
    np.savez_compressed(os.path.join(OUT, f"sim_{sid}.npz"), **sims)
    ev = slice(CAL_ROWS, None)
    valid = np.isfinite(g["per"][ev]) & np.isfinite(g["mot"][ev]) & np.isfinite(g["temp"][ev]) & np.isfinite(g["eda"][ev])
    meta[sid] = dict(base, night=night_hours(g), eval_hours=float(valid.sum() / 3600),
                     cal_hours=float((np.isfinite(g["per"][:CAL_ROWS])).sum() / 3600), n_onsets=int(len(sims["onset_rows"])))
    print(sid, meta[sid], flush=True)
json.dump(meta, open(os.path.join(OUT, "persons.json"), "w"), indent=1)
