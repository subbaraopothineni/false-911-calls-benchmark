"""Semi-synthetic cardiac arrest insertion (Arm A).
For each onset, raw wrist signals from PRE s before to POST s after onset are
taken from the real recording, altered from onset onward according to a
scenario, and turned into the same window features as the background."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from features import bvp_features, acc_motion, slow_mean, WIN_S, FS_BVP, FS_ACC, FS_SLOW
from scipy.signal import butter, sosfiltfilt

PRE, POST = 120, 300
FS = {"BVP": FS_BVP, "ACC": FS_ACC, "TEMP": FS_SLOW, "EDA": FS_SLOW}

SCENARIOS = {
    "default":      dict(k=0.10, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=None),
    "k0.05":        dict(k=0.05, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=None),
    "k0.2":         dict(k=0.20, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=None),
    "k0.4":         dict(k=0.40, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=None),
    "resid_motion": dict(k=0.10, fall=0.5, resid_motion=2.0, temp_slope=0.0, eda_half=None),
    "temp_fall":    dict(k=0.10, fall=0.5, resid_motion=0.0, temp_slope=-0.1, eda_half=None),
    "eda_decay":    dict(k=0.10, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=120.0),
    "leaky_drift":  dict(k=0.10, fall=0.5, resid_motion=0.0, temp_slope=0.0, eda_half=None, drift=(0.3, 1)),
    "all_adverse":  dict(k=0.20, fall=0.5, resid_motion=2.0, temp_slope=-0.1, eda_half=120.0),
}

class Person:
    def __init__(self, d):
        self.d = d; self.m = {}
        for kind in FS:
            x = np.load(os.path.join(d, f"{kind}.npy"), mmap_mode="r")
            seg = np.load(os.path.join(d, f"{kind}_seg.npy")); t0 = np.load(os.path.join(d, f"{kind}_t0.npy"))
            self.m[kind] = (x, seg, t0)
        self.g = dict(np.load(os.path.join(d, "grid.npz")))

    def raw(self, kind, t_ns, dur_s):
        """Raw samples covering [t_ns, t_ns + dur_s), or None if not inside one segment."""
        x, seg, t0 = self.m[kind]; fs = FS[kind]
        for (a, b), s0 in zip(seg, t0):
            i = a + int(round((t_ns - s0) * fs / 1e9)); j = i + int(dur_s * fs)
            if i >= a and j <= b:
                return np.array(x[i:j], dtype=np.float32)
        return None

def eligible_onsets(g, first_eval_row, rng, n):
    per, mot, temp, eda = g["per"], g["mot"], g["temp"], g["eda"]
    ok = np.isfinite(per) & np.isfinite(mot) & np.isfinite(temp) & np.isfinite(eda)
    pulse = np.nan_to_num(per) >= 0.5
    c = np.convolve(pulse.astype(float), np.ones(60), "full")[:len(per)]   # pulse seconds in previous 60 s
    okc = np.convolve(ok.astype(float), np.ones(PRE + POST), "full")[PRE + POST - 1:]
    okc = np.r_[okc, np.zeros(len(per) - len(okc))]
    idx = np.arange(len(per))
    cand = idx[(idx >= first_eval_row + PRE) & (c >= 30) & (np.roll(okc, PRE) >= PRE + POST - 1)]
    return np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))

def alter(raw, onset_s, sc, rng):
    """raw: dict kind -> array starting PRE+WIN_S s before onset. Modifies from onset onward."""
    out = {k: v.copy() for k, v in raw.items()}
    # BVP: non-pulsatile residual scaled to pre-onset pulse amplitude
    fs = FS_BVP; on = onset_s * fs; b = out["BVP"][:, 0]
    pre = b[on - 60 * fs:on]
    sos = butter(3, [0.5, 4.0], btype="band", fs=fs, output="sos")
    y = sosfiltfilt(sos, pre.astype(np.float64)); a_pre = np.percentile(y, 95) - np.percentile(y, 5)
    n = len(b) - on
    noise = sosfiltfilt(butter(2, [0.1, 8.0], btype="band", fs=fs, output="sos"), rng.standard_normal(n + 2 * fs))[fs:fs + n]
    noise = noise / (noise.std() + 1e-9) * (sc["k"] * a_pre / 3.29)
    fc, order = sc.get("drift", (0.05, 2))
    pad = int(20 / fc)
    drift = sosfiltfilt(butter(order, fc, btype="low", fs=fs, output="sos"), rng.standard_normal(n + 2 * pad))[pad:pad + n]
    drift = drift / (drift.std() + 1e-9) * 0.5 * a_pre
    b[on:] = b[on - 1] + noise + drift
    # ACC: optional collapse, then stillness in last posture, optional small residual motion
    fs = FS_ACC; on = onset_s * fs; acc = out["ACC"]
    posture = acc[on - 2 * fs:on].mean(0)
    n = len(acc) - on
    still = posture + rng.normal(0, 0.3, (n, 3))
    if rng.random() < sc["fall"]:
        still[:fs] += rng.normal(0, 30, (fs, 3))
    if sc["resid_motion"] > 0:
        tt = np.arange(n) / fs
        still += sc["resid_motion"] * np.sin(2 * np.pi * 0.1 * tt)[:, None] * rng.normal(1, 0.2, 3)
    acc[on:] = np.round(still)
    # TEMP and EDA
    fs = FS_SLOW; on = onset_s * fs
    tt = np.arange(len(out["TEMP"]) - on) / fs
    t_pre = out["TEMP"][on - 10 * fs:on, 0].mean()
    out["TEMP"][on:, 0] = t_pre + sc["temp_slope"] * tt / 60 + rng.normal(0, 0.02, len(tt))
    e_pre = out["EDA"][on - 10 * fs:on, 0].mean()
    fac = 1.0 if sc["eda_half"] is None else 0.5 ** (tt / sc["eda_half"])
    out["EDA"][on:, 0] = e_pre * fac * (1 + rng.normal(0, 0.02, len(tt)))
    return out

def features_from_raw(raw):
    """Features for each second of the slice, keyed like the grid (window end second)."""
    per, amp = bvp_features(raw["BVP"][:, 0])
    mot = acc_motion(raw["ACC"])
    temp = slow_mean(raw["TEMP"][:, 0]); eda = slow_mean(raw["EDA"][:, 0])
    n = min(len(per), len(mot), len(temp), len(eda))
    return {"per": per[:n], "amp": amp[:n], "mot": mot[:n], "temp": temp[:n], "eda": eda[:n]}

def run_person(d, sid, first_eval_row, n_onsets, seed):
    rng = np.random.default_rng(seed)
    p = Person(d); g = p.g
    onsets = eligible_onsets(g, first_eval_row, rng, n_onsets)
    res = {name: [] for name in SCENARIOS}; kept = []
    for row in onsets:
        t_start_ns = (int(g["t_start"]) + int(row) - PRE - WIN_S) * 10**9
        dur = PRE + WIN_S + POST
        raw = {k: p.raw(k, t_start_ns, dur) for k in FS}
        if any(v is None for v in raw.values()):
            continue
        kept.append(int(row))
        for name, sc in SCENARIOS.items():
            alt = alter(raw, PRE + WIN_S, sc, rng)
            f = features_from_raw(alt)
            res[name].append(np.stack([f[k][:PRE + POST] for k in ["per", "amp", "mot", "temp", "eda"]]))
    out = {"onset_rows": np.array(kept)}
    for name in SCENARIOS:
        out[name] = np.stack(res[name]).astype(np.float32)   # (n_onsets, 5 features, PRE+POST seconds); index PRE = onset
    return out
