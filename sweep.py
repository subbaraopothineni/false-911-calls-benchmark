"""Stage 2a: evaluate every configuration on every person (background + default arrests)."""
import os, sys, json, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from experiment import *

META = json.load(open(os.path.join(WORK, "persons.json")))

def person(sid):
    F, night, s = load(sid, META[sid]); base = META[sid]
    X = s["default"]; out = {}
    for fam in GRID:
        rows = []
        for cfg in configs(fam):
            bg = eval_bg(F, night, cfg, base, False, False)
            lat = eval_arrest(X, cfg, base, False, False)
            r = dict(cfg=cfg, alarms=bg["alarms"], reach_night=bg["reach_night"], lat=lat)
            if fam == "P2":
                bga = eval_bg(F, night, cfg, base, True, True)
                r.update(reach_auto=bga["reach"], reach_night_auto=bga["reach_night"],
                         lat_auto=eval_arrest(X, cfg, base, True, True))
            rows.append(r)
        out[fam] = rows
    pickle.dump(out, open(os.path.join(WORK, f"sweep_{sid}.pkl"), "wb"))
    return sid

if __name__ == "__main__":
    with Pool(4) as p:
        for sid in p.imap_unordered(person, SIDS):
            print("done", sid, flush=True)
