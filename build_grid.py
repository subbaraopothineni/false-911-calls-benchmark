"""Build a per-person table of window features on a common 1 s grid.
Each row is one second (absolute time); NaN where a modality is missing."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from features import bvp_features, acc_motion, slow_mean, FS_BVP, FS_ACC, FS_SLOW, WIN_S

def per_mod(d, kind):
    x = np.load(os.path.join(d, f"{kind}.npy"), mmap_mode="r")
    seg = np.load(os.path.join(d, f"{kind}_seg.npy")); t0 = np.load(os.path.join(d, f"{kind}_t0.npy"))
    return x, seg, t0

def build(d):
    out = {}
    # window k of a segment starting at t0 (ns) covers [t0 + k s, t0 + k s + 8 s): key by its end second
    bvp, seg, t0 = per_mod(d, "BVP")
    start = int(t0.min() // 10**9); end = int(max(t0 + (seg[:, 1] - seg[:, 0]) / FS_BVP * 1e9) // 10**9) + 2
    n = end - start
    for k in ["per", "amp", "mot", "temp", "eda"]:
        out[k] = np.full(n, np.nan, np.float32)
    for (a, b), s0 in zip(seg, t0):
        per, amp = bvp_features(np.asarray(bvp[a:b, 0]))
        i0 = int(round(s0 / 1e9)) - start + WIN_S
        idx = np.arange(len(per)) + i0; ok = (idx >= 0) & (idx < n)
        out["per"][idx[ok]] = per[ok]; out["amp"][idx[ok]] = amp[ok]
    acc, seg, t0 = per_mod(d, "ACC")
    for (a, b), s0 in zip(seg, t0):
        m = acc_motion(np.asarray(acc[a:b]))
        i0 = int(round(s0 / 1e9)) - start + WIN_S
        idx = np.arange(len(m)) + i0; ok = (idx >= 0) & (idx < n); out["mot"][idx[ok]] = m[ok]
    for kind, key in (("TEMP", "temp"), ("EDA", "eda")):
        x, seg, t0 = per_mod(d, kind)
        for (a, b), s0 in zip(seg, t0):
            m = slow_mean(np.asarray(x[a:b, 0]))
            i0 = int(round(s0 / 1e9)) - start + WIN_S
            idx = np.arange(len(m)) + i0; ok = (idx >= 0) & (idx < n); out[key][idx[ok]] = m[ok]
    out["t_start"] = np.int64(start)
    return out

if __name__ == "__main__":
    root = sys.argv[1]
    for sid in sys.argv[2:]:
        d = os.path.join(root, sid)
        if os.path.exists(os.path.join(d, "grid.npz")) or not os.path.exists(os.path.join(d, "done.json")):
            continue
        g = build(d)
        np.savez(os.path.join(d, "grid.npz"), **g)
        valid = np.isfinite(g["per"]) & np.isfinite(g["mot"])
        print(sid, "rows", len(g["per"]), "valid hours", round(valid.sum() / 3600, 1), flush=True)
