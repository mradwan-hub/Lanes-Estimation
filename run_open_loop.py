
"""run_open_loop.py - open-loop Monte-Carlo study (Tables 2-4, Figs. 3-5).

Main study and ablation: 3000 scenarios (seed 1). Robustness / model-mismatch:
13 conditions on the same 1000 scenarios (seed 7, common random numbers).
Reports medians, means, paired bootstrap confidence intervals, ANEES, coverage,
gate statistics and the full-Q consistency check.

Usage:  python run_open_loop.py [--n-main 3000] [--n-sens 1000]
Output: results_static.json   (about 2 min on one laptop core with defaults)
"""
import argparse, json, time
import numpy as np
import lane_from_objects as L

ap = argparse.ArgumentParser()
ap.add_argument("--n-main", type=int, default=3000)
ap.add_argument("--n-sens", type=int, default=1000)
args = ap.parse_args()

def A(r, k): return np.array([x[k] for x in r])

def boot_ci(d, stat=np.median, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(d)
    bs = np.array([stat(d[rng.integers(0, n, n)]) for _ in range(B)])
    return [float(stat(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def summarize(res, ref="PROP"):
    out = {}
    for m, r in res.items():
        rm = A(r, "rmse")
        d = {"rmse_mean": rm.mean(), "rmse_med": np.median(rm), "rmse_p95": np.percentile(rm, 95),
             "e60_mean": np.mean(np.abs(A(r, "e60"))), "e0_mean": np.mean(np.abs(A(r, "e0"))),
             "eth_rms": np.sqrt(np.mean(A(r, "eth")**2)), "eC_rms": np.sqrt(np.mean(A(r, "eC")**2)),
             "anees": A(r, "nees30").mean(), "cov95": A(r, "cov95").mean()}
        d = {k: float(v) for k, v in d.items()}
        if m != ref and ref in res:
            diff = rm - A(res[ref], "rmse")          # positive: P better
            d["dmed_ci"] = boot_ci(diff, np.median)
            d["dmean_ci"] = boot_ci(diff, np.mean)
            d["win_rate"] = float(np.mean(diff > 0))
        out[m] = d
    return out

R = {}
t0 = time.time()
MAIN = {"EP": L.est_B0, "TF": L.est_B1, "TF-G": L.ABLATIONS["TF-G"],
        "RD-I": L.est_DOCI, "RD": L.est_DOC, "PROP": L.est_PROP}
ABL = {k: L.ABLATIONS[k] for k in ["PROP, doc mapping", "PROP, atan2 + orig. k", "PROP, lateral shift",
       "PROP, no gating", "PROP, no anchoring", "PROP, no ego prior", "PROP, no trail",
       "PROP, no tracker state"]}
res, metas = L.run_static_mc(n=args.n_main, seed=1, methods={**MAIN, **ABL})
R["time_main"] = time.time() - t0
R["main"] = summarize({k: res[k] for k in MAIN})
R["ablation"] = summarize({"PROP": res["PROP"], **{k: res[k] for k in ABL}})
lc = np.array([m["lc"] for m in metas]); trans = np.array([m["trans"] for m in metas])
nT = np.array([m["nT"] for m in metas])
R["frac_lc"] = float(lc.mean()); R["frac_trans"] = float(trans.mean())
R["by_nT"] = {m: [float(A(res[m], "rmse")[nT == n].mean()) for n in range(1, 5)] for m in MAIN}
R["by_lc"] = {m: [float(A(res[m], "rmse")[~lc].mean()), float(A(res[m], "rmse")[lc].mean())] for m in MAIN}
R["by_road"] = {m: [float(A(res[m], "rmse")[~trans].mean()), float(A(res[m], "rmse")[trans].mean())] for m in MAIN}
# gate statistics for P (lane-change labels known)
tp = fn = fp = tn = 0
for r in res["PROP"]:
    for ti in r["cand"]:
        acc = ti in r["acc"]; islc = r["lc_t"][ti]
        if islc and not acc: tp += 1
        elif islc and acc: fn += 1
        elif (not islc) and not acc: fp += 1
        else: tn += 1
R["gate"] = {"lc_rejected": tp/(tp+fn), "valid_rejected": fp/(fp+tn), "n_lc": tp+fn, "n_valid": fp+tn}
R["err_curves"] = {m: np.sqrt(np.mean(np.array([x["err_curve"] for x in res[m]])**2, 0)).tolist() for m in MAIN}
# full-Q consistency
L.Q_FULL = True
rq, _ = L.run_static_mc(n=args.n_main, seed=1, methods={"PROP": L.est_PROP})
L.Q_FULL = False
R["fullQ"] = {"anees": float(A(rq["PROP"], "nees30").mean()), "cov95": float(A(rq["PROP"], "cov95").mean()),
              "rmse_mean": float(A(rq["PROP"], "rmse").mean())}
# normalised errors for consistency figure
R["nz"] = {}
for m in ["RD", "TF", "PROP"]:
    e30 = A(res[m], "e30"); ne = A(res[m], "nees30")
    R["nz"][m] = (np.sign(e30)*np.sqrt(ne)).tolist()

# sensitivity and model-mismatch (common random numbers: seed 7 for every condition)
SM = {"EP": L.est_B0, "TF": L.est_B1, "TF-G": L.ABLATIONS["TF-G"], "RD": L.est_DOC, "PROP": L.est_PROP,
      "PROP, lateral shift": L.ABLATIONS["PROP, lateral shift"], "PROP, no tracker state": L.ABLATIONS["PROP, no tracker state"]}
CONDS = [("Nominal", {}), ("eta=0.5", dict(eta=0.5)), ("eta=2", dict(eta=2.0)),
         ("p_lc=0", dict(p_lc=0.0)), ("p_lc=0.3", dict(p_lc=0.3)),
         ("p_hist=0", dict(p_hist=0.0)), ("p_hist=1", dict(p_hist=1.0)),
         ("wander x1.75, short wavelengths", dict(sig_w_gen=0.35, lam_gen=(50.0, 250.0))),
         ("persistent bias 0.25 m", dict(bias_sd=0.25)),
         ("heavy-tailed noise (t3)", dict(noise="t3")),
         ("lane width 3.2-3.8 m", dict(w_range=(3.2, 3.8))),
         ("no curvature rate k_t", dict(no_k=True)),
         ("heading noise x3", dict(th_scale=3.0))]
SENS = {}
for lab, kw in CONDS:
    r_, _ = L.run_static_mc(n=args.n_sens, seed=7, methods=SM, **kw)
    SENS[lab] = {m: {"mean": float(A(r_[m], "rmse").mean()), "med": float(np.median(A(r_[m], "rmse"))),
                     "anees": float(A(r_[m], "nees30").mean())} for m in SM}
    SENS[lab]["_dmed_P_vs_TFG"] = boot_ci(A(r_["TF-G"], "rmse") - A(r_["PROP"], "rmse"), np.median, B=1000)
R["sens"] = SENS
R["time_total_static"] = time.time() - t0
json.dump(R, open("results_static.json", "w"))
print("done", R["time_total_static"])
