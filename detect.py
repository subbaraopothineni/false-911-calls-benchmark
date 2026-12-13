"""Detectors and escalation policies for the 911 pathway (Arm A)."""
import numpy as np

AUTO_PULSE_MARGIN = 0.15   # periodicity above threshold that counts as pulse returned
AUTO_PULSE_RUN = 3         # seconds
AUTO_MOVE = 4.0            # accelerometer std (E4 counts) that counts as purposeful movement
AUTO_MOVE_RUN = 2          # seconds
WINDOW = 20                # seconds, total user-cancel window (two 10 s tiers)

def baseline(g, n_rows):
    """Person-specific reference values from the first n_rows seconds only."""
    per, amp, mot, temp, eda = (g[k][:n_rows] for k in ["per", "amp", "mot", "temp", "eda"])
    ref = np.isfinite(per) & np.isfinite(mot) & np.isfinite(temp) & np.isfinite(eda) & (per > 0.6) & (mot < 1.0)
    if ref.sum() < 600:
        raise ValueError("too little clean reference data")
    return {"A_ref": float(np.median(amp[ref])), "T5": float(np.percentile(temp[ref], 5)),
            "E5": float(np.percentile(eda[ref], 5)), "ref_hours": float(ref.sum() / 3600)}

def condition(F, cfg, base):
    """F: dict of feature arrays. Returns boolean 'suspected pulse loss' per second."""
    per, amp, mot, temp, eda = (np.nan_to_num(F[k], nan=np.nan) for k in ["per", "amp", "mot", "temp", "eda"])
    with np.errstate(invalid="ignore"):
        c = per < cfg["tp"]
        if cfg["sys"] in ("b", "P1", "P2"):
            c &= mot < cfg["tm"]
        if cfg["sys"] == "b":
            c &= amp < cfg["ta"]
        if cfg["sys"] in ("P1", "P2"):
            c &= amp < cfg["ta"] * base["A_ref"]
        if cfg["sys"] == "P2":
            c &= (temp >= base["T5"] - cfg["tmargin"]) & (eda >= max(0.5 * base["E5"], 0.01))
    return c & np.isfinite(per) & np.isfinite(mot)

def alarm_times(c, D):
    """One alarm per run of True lasting at least D s, raised at run start + D - 1."""
    x = np.r_[False, c, False].astype(np.int8)
    d = np.diff(x); starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    keep = (ends - starts) >= D
    return starts[keep] + D - 1

def _runs_at_least(b, n):
    """b boolean; returns array r where r[i] True if b[i-n+1..i] all True."""
    cs = np.cumsum(np.r_[0, b.astype(np.int32)])
    out = np.zeros(len(b), bool)
    if len(b) >= n:
        out[n - 1:] = (cs[n:] - cs[:-n]) == n
    return out

def auto_cancel(F, ta, cfg, base):
    """True where the system itself cancels an alarm raised at ta during the window."""
    per, amp, mot = F["per"], F["amp"], F["mot"]
    thr_amp = cfg["ta"] * base["A_ref"]
    with np.errstate(invalid="ignore"):
        pulse_ok = _runs_at_least(np.nan_to_num(per) >= cfg["tp"] + AUTO_PULSE_MARGIN, AUTO_PULSE_RUN) & \
                   _runs_at_least(np.nan_to_num(amp) >= thr_amp, AUTO_PULSE_RUN)
        move = _runs_at_least(np.nan_to_num(mot) >= AUTO_MOVE, AUTO_MOVE_RUN)
    ev = np.cumsum(np.r_[0, (pulse_ok | move).astype(np.int32)])
    lo = np.minimum(ta + 1, len(per)); hi = np.minimum(ta + WINDOW + 1, len(per))
    return (ev[hi] - ev[lo]) > 0

def run(F, cfg, base):
    """Returns alarm times and whether each reaches the user-cancel stage."""
    c = condition(F, cfg, base)
    ta = alarm_times(c, cfg["D"])
    if cfg.get("auto"):
        ac = auto_cancel(F, ta, cfg, base)
    else:
        ac = np.zeros(len(ta), bool)
    return ta, ac
