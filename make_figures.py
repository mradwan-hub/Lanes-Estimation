"""make_figures.py - Figures 1-7 of the manuscript and the verification numbers
of Sec. 3.1 (exact parallel-curve check of Propositions 1-2, Jacobian check).

Requires results_static.json (run_open_loop.py) and results_cl.json
(run_closed_loop.py). Figures 1-2 need no results file.
Usage:  python make_figures.py        Output: figs/fig1.png ... figs/fig7.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import lane_from_objects as L

OUT = "figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 200, "savefig.bbox": "tight"})
COL = {"EP": "#7f7f7f", "TF": "#9467bd", "TF-G": "#e377c2", "RD-I": "#ff7f0e", "RD": "#d62728",
       "PROP": "#1f77b4", "ORACLE": "#2ca02c", "DR": "#bcbd22"}
LAB = {"PROP": "P", "TF-G": "TF-G", "TF": "TF", "EP": "EP", "RD": "RD", "RD-I": "RD-I"}

# ---------------------------------------------------------------- Fig. 1 geometry
fig, ax = plt.subplots(figsize=(5.2, 3.8))
Ct, th_t, yt, yb = 1/12, np.deg2rad(15), 4.0, 1.2
cx, cy = -np.sin(th_t)/Ct, yt + np.cos(th_t)/Ct
for Rr, col, lab in [(1/Ct, "#1f77b4", "road-user path (radius $1/C_t$)"),
                     (np.hypot(cx, cy - yb), "#d62728", "lane boundary (radius $1/C$)")]:
    a = np.linspace(np.deg2rad(-112), np.deg2rad(-28), 200)
    ax.plot(cx + Rr*np.cos(a), cy + Rr*np.sin(a), color=col, lw=1.6, label=lab)
ax.plot([cx, 0], [cy, yt], "b:", lw=0.8); ax.plot([cx, 0], [cy, yb], "r:", lw=0.8)
ax.plot(cx, cy, "k+", ms=8); ax.text(cx + 0.6, cy + 0.5, "common centre", fontsize=7)
ax.add_patch(plt.Rectangle((-4.5, -0.9), 4.5, 1.8, fc="0.8", ec="k")); ax.text(-3.5, -0.3, "ego", fontsize=7)
ax.annotate("", (13, 0), (-5, 0), arrowprops=dict(arrowstyle="->"))
ax.annotate("", (-5, 9), (-5, -2), arrowprops=dict(arrowstyle="->"))
ax.text(13.2, -0.3, "x"); ax.text(-5.6, 9.2, "y")
ax.plot([0, 0], [yb, yt], "k-", lw=1.2); ax.text(0.4, (yb + yt)/2, r"$\Delta$", fontsize=10)
ax.plot(0, yt, "bo", ms=4); ax.plot(0, yb, "ro", ms=4)
ax.annotate("", (6*np.cos(th_t), yt + 6*np.sin(th_t)), (0, yt), arrowprops=dict(arrowstyle="->", color="b"))
ax.text(5.0, yt + 1.9, r"$\theta_t$", color="b")
ax.annotate("", (6*np.cos(0.1), yb + 6*np.sin(0.1)), (0, yb), arrowprops=dict(arrowstyle="->", color="r"))
ax.text(6.2, yb + 0.1, r"$\theta$", color="r")
ax.set_xlim(-8, 14); ax.set_ylim(-2.5, 17.5); ax.set_aspect("equal"); ax.grid(False)
ax.legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.55)); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(f"{OUT}/fig1.png"); plt.close(fig)


# ---------------------------------------------------------------- Fig. 2 + Sec. 3.1 numbers
def verify(theta_t, Ct, kt, dn):
    """Boundary state of an exact parallel curve vs. the closed-form mappings."""
    s = np.arange(-150, 150.001, 0.05)
    x, y, psi = L.integrate_curve(s, Ct + kt*s)
    X = np.cos(theta_t)*x - np.sin(theta_t)*y
    Y = np.sin(theta_t)*x + np.cos(theta_t)*y + 2.0
    th, C, K = L.curve_states(X, Y, s)
    j = L.x_crossing(X, len(X)); yt_, tt, Ct_, kt_ = L.interp_at(j, X, Y, th, C, K)
    BX, BY = L.offset_curve(X, Y, psi + theta_t, -dn)
    bth, bC, bK = L.curve_states(BX, BY, s)
    jb = L.x_crossing(BX, len(BX)); yb_, tb, Cb, Kb = L.interp_at(jb, BX, BY, bth, bC, bK)
    o = {v: L.offset_map(yt_ - yb_, tt, Ct_, kt_, v)[0] for v in ["doc", "corrected"]}
    return np.r_[tb, Cb, Kb, o["doc"], o["corrected"], Ct_]


ths = np.linspace(-0.15, 0.15, 61)
v0 = np.array([verify(t, 1/250, 0.0, 3.5) for t in ths])
v1 = np.array([verify(t, 1/250, 1e-5, 3.5) for t in ths])
rng = np.random.default_rng(0); jerr = []
for _ in range(500):
    p = np.array([rng.uniform(-6, 6), rng.uniform(-0.15, 0.15), rng.uniform(-1/200, 1/200), rng.uniform(-3e-5, 3e-5)])
    _, J = L.offset_map(*p); Jn = np.zeros_like(J)
    for i in range(4):
        h = abs(p[i])*1e-6 + 1e-14; pp, pm = p.copy(), p.copy(); pp[i] += h; pm[i] -= h
        Jn[:, i] = (L.offset_map(*pp)[0] - L.offset_map(*pm)[0])/(2*h)
    jerr.append(np.max(np.abs(J - Jn))/np.max(np.abs(J)))
VER = {"max heading error, arccos [rad]": np.max(np.abs(v1[:, 3] - v1[:, 0])),
       "max heading error, atan2 [rad]": np.max(np.abs(v1[:, 6] - v1[:, 0])),
       "max sharpness error, initial, kt=0 [1/m2]": np.max(np.abs(v0[:, 5] - v0[:, 2])),
       "max sharpness error, revised, kt=0 [1/m2]": np.max(np.abs(v0[:, 8] - v0[:, 2])),
       "max sharpness error, initial, kt=1e-5 [1/m2]": np.max(np.abs(v1[:, 5] - v1[:, 2])),
       "max sharpness error, revised, kt=1e-5 [1/m2]": np.max(np.abs(v1[:, 8] - v1[:, 2])),
       "max curvature rel. error, concentric": np.max(np.abs(v1[:, 7] - v1[:, 1])/np.abs(v1[:, 1])),
       "max curvature rel. error, lateral shift": np.max(np.abs(v1[:, 9] - v1[:, 1])/np.abs(v1[:, 1])),
       "max Jacobian rel. error vs finite differences": np.max(jerr)}
print("Verification (Sec. 3.1):")
for k, v in VER.items():
    print(f"  {k:48s} {v:.3g}")

fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
ax[0].plot(np.rad2deg(ths), np.rad2deg(v1[:, 3] - v1[:, 0]), "r-", label="initial design (arccos)")
ax[0].plot(np.rad2deg(ths), np.rad2deg(v1[:, 6] - v1[:, 0]), "b--", label="sign-consistent (atan2)")
ax[0].set_xlabel(r"$\theta_t$ [deg]"); ax[0].set_ylabel("heading error [deg]"); ax[0].legend(fontsize=7)
ax[0].set_title("(a) boundary heading")
ax[1].plot(np.rad2deg(ths), 1e6*(v0[:, 5] - v0[:, 2]), "r-", label=r"initial, $k_t=0$")
ax[1].plot(np.rad2deg(ths), 1e6*(v1[:, 5] - v1[:, 2]), "r:", label=r"initial, $k_t=10^{-5}$")
ax[1].plot(np.rad2deg(ths), 1e6*(v0[:, 8] - v0[:, 2]), "b--", label=r"revised, $k_t=0$")
ax[1].plot(np.rad2deg(ths), 1e6*(v1[:, 8] - v1[:, 2]), "c-.", label=r"revised, $k_t=10^{-5}$")
ax[1].set_xlabel(r"$\theta_t$ [deg]"); ax[1].set_ylabel(r"$k$ error [$10^{-6}$ m$^{-2}$]"); ax[1].legend(fontsize=7)
ax[1].set_title("(b) boundary sharpness")
ax[2].plot(np.rad2deg(ths), 100*(v1[:, 9] - v1[:, 1])/v1[:, 1], "m-", label=r"lateral shift ($C=C_t$)")
ax[2].plot(np.rad2deg(ths), 100*(v1[:, 7] - v1[:, 1])/v1[:, 1], "b--", label=r"concentric ($C_t/\sqrt{D}$)")
ax[2].set_xlabel(r"$\theta_t$ [deg]"); ax[2].set_ylabel("curvature error [%]"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) boundary curvature")
fig.tight_layout(); fig.savefig(f"{OUT}/fig2.png"); plt.close(fig)

# ---------------------------------------------------------------- Figs. 3-5 (open loop)
if os.path.exists("results_static.json"):
    RS = json.load(open("results_static.json"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); xg = np.arange(0, 61)
    for m in ["EP", "TF", "RD-I", "RD", "TF-G", "PROP"]:
        ls = "--" if m == "TF-G" else "-"
        ax[0].plot(xg, RS["err_curves"][m], color=COL[m], label=LAB[m], ls=ls)
        ax[1].plot(range(1, 5), RS["by_nT"][m], marker="o", color=COL[m], label=LAB[m], ls=ls)
    ax[0].set_yscale("log"); ax[0].set_xlabel("look-ahead distance x [m]"); ax[0].set_ylabel("RMS lateral error [m]")
    ax[0].legend(fontsize=7, ncol=2); ax[0].set_title("(a) error versus look-ahead")
    ax[1].set_yscale("log"); ax[1].set_xlabel("number of tracked road users"); ax[1].set_ylabel("mean RMSE over 0-60 m [m]")
    ax[1].set_xticks([1, 2, 3, 4]); ax[1].set_title("(b) effect of the number of road users")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3.png"); plt.close(fig)

    conds = list(RS["sens"].keys())
    lbl = {"Nominal": "nominal", "eta=0.5": "noise x0.5", "eta=2": "noise x2", "p_lc=0": "no lane changes",
           "p_lc=0.3": "lane-change prob. 0.3", "p_hist=0": "no history", "p_hist=1": "full history",
           "wander x1.75, short wavelengths": "wander x1.75, short wavel.",
           "persistent bias 0.25 m": "persistent offset 0.25 m", "heavy-tailed noise (t3)": "heavy-tailed noise",
           "lane width 3.2-3.8 m": "lane width 3.2-3.8 m", "no curvature rate k_t": "no curvature rate",
           "heading noise x3": "heading noise x3"}
    fig, ax = plt.subplots(figsize=(10, 3.4)); ms = ["EP", "TF", "RD", "TF-G", "PROP"]; wdt = 0.16
    for i, m in enumerate(ms):
        ax.bar(np.arange(len(conds)) + (i - 2)*wdt, [RS["sens"][c][m]["med"] for c in conds], wdt,
               color=COL[m], label=LAB[m])
    ax.set_xticks(np.arange(len(conds))); ax.set_xticklabels([lbl.get(c, c) for c in conds], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("median RMSE over 0-60 m [m]"); ax.set_yscale("log"); ax.legend(fontsize=7, ncol=5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 3)); bins = np.linspace(-8, 8, 81); g = np.linspace(-8, 8, 400)
    for m in ["RD", "TF", "PROP"]:
        h, _ = np.histogram(np.array(RS["nz"][m]), bins=bins, density=True)
        ax.step(0.5*(bins[1:] + bins[:-1]), np.where(h > 0, h, np.nan), where="mid", color=COL[m], label=LAB[m])
    ax.plot(g, stats.norm.pdf(g), "k--", label="N(0,1)"); ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
    ax.set_xlabel(r"normalised error $e(30\,\mathrm{m})/\hat\sigma_y(30\,\mathrm{m})$"); ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5.png"); plt.close(fig)
else:
    print("results_static.json not found: Figs. 3-5 skipped (run run_open_loop.py)")

# ---------------------------------------------------------------- Figs. 6-7 (closed loop)
if os.path.exists("results_cl.json"):
    RC = json.load(open("results_cl.json"))
    tr = RC["trace"]
    CC = {"ORACLE": COL["ORACLE"], "B1 trail-fit": COL["TF"], "DOC": COL["RD"], "PROP-OL": "#17becf", "PROP-CL": COL["PROP"]}
    LL = {"ORACLE": "ORACLE", "B1 trail-fit": "TF", "DOC": "RD", "PROP-OL": "P-OL", "PROP-CL": "P-CL"}
    fig, ax = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for m in CC:
        if m not in tr:
            continue
        t = np.array(tr[m]["t"]); e = np.array(tr[m]["e"]); d = np.array(tr[m]["delta"])
        ax[0].plot(t, e, color=CC[m], lw=1, label=LL[m]); ax[1].plot(t, d, color=CC[m], lw=1)
        if t[-1] < 59:
            ax[0].plot(t[-1], np.clip(e[-1], -1.45, 1.45), "x", color=CC[m], ms=9, mew=2)
    for a in ax:
        a.axvspan(23.5, 27.5, color="k", alpha=0.08); a.axvspan(43.5, 47.5, color="k", alpha=0.08)
    ax[0].axhline(0.85, color="k", ls=":"); ax[0].axhline(-0.85, color="k", ls=":"); ax[0].set_ylim(-1.5, 1.5)
    ax[0].set_ylabel("lateral deviation [m]"); ax[0].legend(fontsize=7, ncol=5)
    ax[1].set_ylabel("steering angle [deg]"); ax[1].set_xlabel("time [s]"); ax[1].set_ylim(-3, 3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6.png"); plt.close(fig)

    O = RC["OUT"]; durs = ["3", "5", "10", "20"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.0))
    for m, lab, col in [("DR", "DR (dead reckoning)", COL["DR"]), ("TF-G-CL", "TF-G-CL", COL["TF-G"]),
                        ("PROP-CL", "P-CL", COL["PROP"]), ("DOC", "RD", COL["RD"])]:
        ax[0].plot([int(d) for d in durs], [O[m][d]["max_med"] for d in durs], "o-", color=col, label=lab)
        ax[1].plot([int(d) for d in durs], [100*O[m][d]["dep"] for d in durs], "o-", color=col, label=lab)
    ax[0].axhline(0.85, color="k", ls=":"); ax[0].set_xlabel("outage duration [s]")
    ax[0].set_ylabel("median of max. deviation [m]"); ax[0].set_title("(a) peak lateral deviation"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("outage duration [s]"); ax[1].set_ylabel("runs with lane departure [%]")
    ax[1].set_title("(b) lane-departure rate")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig7.png"); plt.close(fig)
else:
    print("results_cl.json not found: Figs. 6-7 skipped (run run_closed_loop.py)")
print("figures written to", OUT)
