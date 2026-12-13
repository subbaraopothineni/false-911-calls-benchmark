"""Arm B: RR-interval AF detector on four open PhysioNet databases, routed to a
notification-only tier. Record-level cross-validation; no record appears in both
training and test folds."""
import os, json, warnings, numpy as np, wfdb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
warnings.filterwarnings("ignore")
RR = os.path.join(os.environ.get("BENCH_DATA", "/home/user/data"), "rr"); OUT = os.environ.get("BENCH_WORK", "/home/user/study/work")
WIN, HOP = 120, 60          # seconds

def rhythm_intervals(ann, n_end):
    """List of (start_sample, end_sample, label) from rhythm aux notes."""
    idx = [i for i, a in enumerate(ann.aux_note) if a.startswith("(")]
    out = []
    for j, i in enumerate(idx):
        s = ann.sample[i]; e = ann.sample[idx[j + 1]] if j + 1 < len(idx) else n_end
        out.append((s, e, ann.aux_note[i].strip("(").strip("\x00")))
    return out

def load_records():
    recs = []
    for db, beat_ext, rhy_ext in (("ltafdb", "atr", "atr"), ("afdb", "qrs", "atr"), ("nsr2db", "ecg", None), ("chf2db", "ecg", None)):
        names = [l.strip() for l in open(os.path.join(RR, db, "RECORDS")) if l.strip()]
        for r in names:
            p = os.path.join(RR, db, r)
            try:
                b = wfdb.rdann(p, beat_ext)
            except Exception:
                continue
            fs = b.fs
            beat_sym = set("NLRBAaJSVrFejnE/fQ?")
            keep = np.array([s in beat_sym for s in b.symbol])
            t = b.sample[keep] / fs
            rhy = []
            if rhy_ext:
                a = wfdb.rdann(p, rhy_ext)
                rhy = [(s / fs, e / fs, lab) for s, e, lab in rhythm_intervals(a, b.sample[-1] + 1)]
            recs.append(dict(db=db, rec=r, t=t, rhy=rhy))
    return recs

def af_episodes(rhy, max_gap=60.0):
    """AF intervals merged across interruptions of at most max_gap seconds
    (e.g. brief runs labelled VT inside an AF episode)."""
    iv = sorted((a, b) for a, b, lab in rhy if lab == "AFIB")
    out = []
    for a, b in iv:
        if out and a - out[-1][1] <= max_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]

def cosen(rr, m=1, r=0.03):
    """Coefficient of sample entropy (Lake & Moorman 2011), fixed tolerance in seconds."""
    x = rr; n = len(x)
    if n < 10:
        return np.nan
    def count(mm):
        X = np.lib.stride_tricks.sliding_window_view(x, mm)
        d = np.abs(X[:, None, :] - X[None, :, :]).max(-1)
        return ((d <= r).sum() - len(X)) / 2
    B = count(m); A = count(m + 1)
    if A <= 0 or B <= 0:
        return np.nan
    return -np.log(A / B) + np.log(2 * r) - np.log(np.mean(x))

def window_features(t):
    rr = np.diff(t); tb = t[1:]
    rr_ok = (rr > 0.25) & (rr < 2.5)
    starts = np.arange(tb[0], tb[-1] - WIN, HOP) if len(tb) > 2 else np.array([])
    feats, centers = [], []
    lo = np.searchsorted(tb, starts); hi = np.searchsorted(tb, starts + WIN)
    for s, a, b in zip(starts, lo, hi):
        x = rr[a:b][rr_ok[a:b]]
        if len(x) < 40:
            continue
        dx = np.diff(x)
        rmssd = np.sqrt(np.mean(dx ** 2)) / np.mean(x)
        pnn = np.mean(np.abs(dx) > 0.05)
        tpr = np.mean((dx[1:] * dx[:-1]) < 0)
        mad = np.median(np.abs(x - np.median(x))) / np.median(x)
        feats.append([rmssd, pnn, tpr, mad, cosen(x), 60 / np.mean(x)]); centers.append(s)
    return np.array(feats), np.array(centers)

def af_fraction(rhy, s, e):
    tot = 0.0; other = 0.0
    for a, b, lab in rhy:
        ov = max(0.0, min(b, e) - max(a, s))
        if lab == "AFIB": tot += ov
        elif lab in ("AFL",): other += ov
    return tot / (e - s), other / (e - s)

def main():
    recs = load_records()
    X, y, grp, rec_i, cen, exclude = [], [], [], [], [], []
    for i, r in enumerate(recs):
        F, C = window_features(r["t"])
        for f, c in zip(F, C):
            af, afl = af_fraction(r["rhy"], c, c + WIN) if r["rhy"] else (0.0, 0.0)
            X.append(f); y.append(af >= 0.5); grp.append(i); cen.append(c); exclude.append(afl > 0)
    X = np.array(X); y = np.array(y); grp = np.array(grp); cen = np.array(cen); exclude = np.array(exclude)
    good = np.isfinite(X).all(1) & ~exclude
    X, y, grp, cen = X[good], y[good], grp[good], cen[good]
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, grp):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
        m.fit(X[tr], y[tr]); prob[te] = m.predict_proba(X[te])[:, 1]
    pred = prob >= 0.5
    from sklearn.metrics import roc_auc_score
    res = {"n_records": len(recs), "n_windows": int(len(y)), "af_windows": int(y.sum()),
           "window_auc": float(roc_auc_score(y, prob)),
           "window_sens": float(pred[y].mean()), "window_spec": float(1 - pred[~y].mean())}
    # notification rule: AF in N consecutive windows -> one notification per run
    res["rules"] = {}
    for N in (1, 5, 15, 30):
        per_db = {}
        ep_hit = ep_tot = 0
        for i, r in enumerate(recs):
            m = grp == i
            if not m.any():
                continue
            o = np.argsort(cen[m]); p = pred[m][o]; yy = y[m][o]
            x = np.r_[0, p.astype(int), 0]; d = np.diff(x)
            st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
            notif = [(s, e) for s, e in zip(st, en) if e - s >= N]
            false = sum(1 for s, e in notif if yy[s:s + N].mean() < 0.5)
            true = len(notif) - false
            hours = len(p) * HOP / 3600
            dd = per_db.setdefault(r["db"], dict(hours=0.0, false=0, true=0, records=0, records_with_false=0))
            dd["hours"] += hours; dd["false"] += false; dd["true"] += true; dd["records"] += 1
            dd["records_with_false"] += int(false > 0)
            # AF episodes of at least 30 min in the reference labels
            cs = cen[m][o]
            for a, b in af_episodes(r["rhy"]):
                if b - a >= 1800:
                    ep_tot += 1
                    hit = any(cs[s] <= b and cs[e - 1] + WIN >= a for s, e in notif)
                    ep_hit += int(hit)
        for dbn, dd in per_db.items():
            yrs = dd["hours"] / 8760
            dd["false_per_1000_user_years"] = 1000 * dd["false"] / yrs
            from scipy.stats import chi2
            k = dd["false"]; lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2; hi = chi2.ppf(0.975, 2 * k + 2) / 2
            dd["false_per_user_year_ci"] = [lo / yrs, hi / yrs]
            dd["calls_if_routed_to_911_per_1000_user_years"] = 1000 * (dd["false"] + dd["true"]) / yrs
        res["rules"][str(N)] = dict(per_db=per_db, af_episodes_30min=ep_tot, detected=ep_hit)
    json.dump(res, open(os.path.join(OUT, "armb_results.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
