"""Figures for the manuscript, from results.json and the sweep files."""
import os, sys, json, pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from experiment import WORK, SIDS, SYSTEMS, WINDOW, POST, PRE, KEYS, P_UNC_20
P_UNC_MEAN = P_UNC_20[0] / (P_UNC_20[0] + P_UNC_20[1])

FIG = os.environ.get("BENCH_FIG", "/home/user/study/figures"); os.makedirs(FIG, exist_ok=True)
R = json.load(open(os.path.join(WORK, "results.json")))
META = json.load(open(os.path.join(WORK, "persons.json")))
LAB = {"a": "(a) Single threshold", "b": "(b) Pulse loss + stillness", "c": "(c) (b) + 20 s cancel window",
       "P1W": "(c) + personal baseline", "P2W": "+ on-wrist agreement", "P": "Proposed: + automatic re-check"}
plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight"})

def fig_rates():
    S = list(SYSTEMS); y = np.arange(len(S))[::-1]; FLOOR = 1.0
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for i, s in enumerate(S):
        r = R["systems"][s]; v = r["false_911_per_1000_user_years"]
        lo, hi = r["false_911_ci"]; up = r["false_911_upper_exact"]
        ax[0].plot([max(lo, FLOOR), up], [y[i], y[i]], color="0.75", lw=3, solid_capstyle="butt")
        if hi > 0:
            ax[0].plot([max(lo, FLOOR), hi], [y[i], y[i]], color="k", lw=1.2)
        if v > 0:
            ax[0].plot(v, y[i], "o", color="k")
        else:
            ax[0].plot(FLOOR, y[i], marker="<", color="k"); ax[0].text(FLOOR * 1.3, y[i] + 0.18, "0 observed", fontsize=6)
        ax[1].errorbar(r["sensitivity"] * 100, y[i], xerr=[[100 * (r["sensitivity"] - r["sensitivity_ci"][0])], [100 * (r["sensitivity_ci"][1] - r["sensitivity"])]], fmt="o", color="k", capsize=2)
    ax[0].axvline(46, ls="--", color="gray", lw=0.8); ax[0].text(50, y[-1] - 0.45, "46 per 1,000 (published reference)", fontsize=6)
    ax[0].set_xscale("log"); ax[0].set_xlim(FLOOR * 0.8, 3e4)
    ax[0].set_xlabel("False 911 calls per 1,000 user-years, held-out persons\n(dot: estimate; black: bootstrap 95% CI; grey: exact upper bound)")
    ax[1].set_xlabel("Simulated arrests leading to a 911 call (%)"); ax[1].set_xlim(0, 101)
    ax[0].set_yticks(y); ax[0].set_yticklabels([LAB[s] for s in S])
    fig.savefig(os.path.join(FIG, "fig2_rates.png")); plt.close(fig)

def fig_tradeoff():
    fams = [("a", "lat", "alarms", "(a)"), ("b", "lat", "alarms", "(b)"), ("P1", "lat", "alarms", "personal baseline"),
            ("P2", "lat", "alarms", "+ on-wrist"), ("P2", "lat_auto", "reach_auto", "+ automatic re-check")]
    sw = {s: pickle.load(open(os.path.join(WORK, f"sweep_{s}.pkl"), "rb")) for s in SIDS}
    days = sum(META[s]["eval_hours"] for s in SIDS) / 24
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for fam, lk, ak, lab in fams:
        n = len(sw[SIDS[0]][fam]); pts = []
        for j in range(n):
            A = sum(sw[s][fam][j][ak] for s in SIDS)
            sens = np.mean(np.concatenate([np.isfinite(sw[s][fam][j][lk]) for s in SIDS]))
            pts.append((A / days, sens))
        pts = np.array(pts); o = np.argsort(pts[:, 0]); best = -1; fr = []
        for x, s in pts[o]:
            if s > best:
                fr.append((x, s)); best = s
        fr = np.array(fr); ax.step(np.maximum(fr[:, 0], 1e-3), 100 * fr[:, 1], where="post", label=lab)
    xb = 46 / 1000 / P_UNC_MEAN / 365
    ax.axvline(xb, ls="--", color="gray", lw=0.8); ax.text(xb * 1.1, 3, "46 per 1,000 user-years\nafter a 99.6% cancel rate", fontsize=5.5)
    ax.set_xscale("log"); ax.set_xlabel("Alarms reaching the wearer per user-day\n(all 16 persons, in-sample, best settings on the grid)"); ax.set_ylabel("Simulated arrests detected (%)")
    ax.legend(fontsize=6, frameon=False, loc="center right"); ax.set_ylim(0, 101)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100]); ax.set_xticklabels(["0", "0.01", "0.1", "1", "10", "100"])
    fig.savefig(os.path.join(FIG, "fig3_tradeoff.png")); plt.close(fig)

def fig_example():
    s = SIDS[0]; sim = np.load(os.path.join(WORK, f"sim_{s}.npz")); X = sim["default"][0]
    t = np.arange(X.shape[1]) - PRE
    fig, ax = plt.subplots(3, 1, figsize=(3.6, 3.4), sharex=True)
    for a, k, lab in zip(ax, [0, 1, 2], ["Pulse periodicity", "Pulse amplitude", "Wrist motion"]):
        a.plot(t, X[k], lw=0.8, color="k"); a.axvline(0, color="r", lw=0.8); a.set_ylabel(lab, fontsize=7)
    ax[-1].set_xlabel("Seconds from simulated arrest onset")
    fig.savefig(os.path.join(FIG, "fig1_example.png")); plt.close(fig)

def fig_scenarios():
    scn = list(R["scenarios"]["P"].keys())
    NAMES = {"default": "Default", "k0.05": "Less residual\nsignal", "k0.2": "2x residual\nsignal", "k0.4": "4x residual\nsignal", "resid_motion": "Residual\nmotion", "temp_fall": "Skin cooling", "eda_decay": "EDA decay", "leaky_drift": "Pulse-band\ndrift", "all_adverse": "All adverse"}; S = ["P2W", "P"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6)); w = 0.38; x = np.arange(len(scn))
    for i, s in enumerate(S):
        ax.bar(x + (i - 0.5) * w, [100 * R["scenarios"][s][k]["sensitivity"] for k in scn], w, label=LAB[s])
    ax.set_xticks(x); ax.set_xticklabels([NAMES[k] for k in scn], rotation=60, ha="right", fontsize=6); ax.set_ylabel("Arrests detected (%)")
    ax.set_ylim(0, 105); ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(FIG, "fig4_scenarios.png")); plt.close(fig)

if __name__ == "__main__":
    fig_example(); fig_rates(); fig_tradeoff(); fig_scenarios(); print(os.listdir(FIG))
