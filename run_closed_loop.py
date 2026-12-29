"""run_closed_loop.py - closed-loop lane keeping and camera-outage studies
(Tables 5-6, Figs. 6-7) and the temporal Kalman-filter check of Sec. 4.3.

  * Lane keeping without markings: 30 roads (seeds 100-129), 60 s at 25 m/s,
    methods ORACLE, TF, RD-I, RD, TF-G-CL, P-OL, P-CL.
  * Camera outages of 3/5/10/20 s on 20 roads (seeds 200-219), fallbacks
    DR (dead reckoning), RD, TF-G-CL, P-CL.
  * Kalman-filter tuning check on separate roads (seeds 200-202).

Usage:  python run_closed_loop.py [--workers 4] [--quick]
Output: results_cl.json   (about 6-10 min with 2 workers; --quick: 3 roads)
"""
import argparse, json, time
import numpy as np
from multiprocessing import Pool
import lane_from_objects as L

# manuscript label <- code label
LAB = {"ORACLE": "ORACLE", "B1 trail-fit": "TF", "DOC-I": "RD-I", "DOC": "RD",
       "TF-G-CL": "TF-G-CL", "PROP-OL": "P-OL", "PROP-CL": "P-CL", "DR": "DR"}


def job_full(m, seeds):
    rows, trace = [], None
    for sd in seeds:
        r = L.run_closed_loop(m, sd, T=60.0)
        e, de = r["e"], r["delta"]
        rows.append({"rms": float(np.sqrt(np.mean(e**2))), "max": float(np.abs(e).max()),
                     "out05": float(np.mean(np.abs(e) > 0.5)), "dep": float(np.mean(np.abs(e) > 0.85)),
                     "completed": float(r["completed"]), "anydep": float(np.any(np.abs(e) > 0.85)),
                     "srate": float(np.rad2deg(np.sqrt(np.mean((np.diff(de)/0.05)**2)))),
                     "t_us": float(r["t_est_us"]), "n0": float(np.mean(r["n_used"] == 0))})
        if sd == 100:
            trace = {"t": r["t"][::2].tolist(), "e": r["e"][::2].tolist(),
                     "delta": np.rad2deg(r["delta"][::2]).tolist()}
    return rows, trace


def job_outage(m, dur, seeds, t_on=8.0):
    rows = []
    for sd in seeds:
        r = L.run_closed_loop(m, sd, T=t_on + dur + 4.0, outage=(t_on, t_on + dur))
        e = r["e"][r["t"] >= t_on]
        rows.append({"max": float(np.abs(e).max()), "dep": float(np.any(np.abs(e) > 0.85)),
                     "exit": float(r["completed"] < 1.0), "rms": float(np.sqrt(np.mean(e**2)))})
    return rows


def job_kf(meth, gamma, seeds):
    vals = [L.run_closed_loop(meth, sd, T=60.0, gamma=gamma) for sd in seeds]
    return {"rms": float(np.mean([np.sqrt(np.mean(v["e"]**2)) for v in vals])),
            "completed": float(np.mean([v["completed"] for v in vals]))}


def run(job):
    kind = job[0]
    if kind == "full":
        return job, job_full(job[1], job[2])
    if kind == "out":
        return job, job_outage(job[1], job[2], job[3])
    return job, job_kf(job[1], job[2], job[3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="3 roads per study (smoke test)")
    a = ap.parse_args()
    S = list(range(100, 103)) if a.quick else list(range(100, 130))
    SO = list(range(200, 203)) if a.quick else list(range(200, 220))
    halves = [S[:len(S)//2], S[len(S)//2:]]
    jobs = [("full", m, h) for m in ["PROP-CL", "PROP-OL", "TF-G-CL", "ORACLE", "B1 trail-fit", "DOC-I", "DOC"]
            for h in halves]
    jobs += [("out", m, d, SO) for m in ["DR", "DOC", "TF-G-CL", "PROP-CL"] for d in (3, 5, 10, 20)]
    jobs += [("kf", m, g, [200, 201, 202]) for m, g in [("PROP-CL", 4.0), ("PROP-KF", 1.0),
                                                       ("PROP-KF", 4.0), ("PROP-KF", 10.0)]]
    t0 = time.time()
    with Pool(a.workers) as p:
        out = p.map(run, jobs, chunksize=1)

    full, trace, OUT, KF = {}, {}, {}, {}
    for job, res in out:
        if job[0] == "full":
            rows, tr = res
            full.setdefault(job[1], []).extend(rows)
            if tr:
                trace[job[1]] = tr
        elif job[0] == "out":
            mx = np.array([r["max"] for r in res])
            OUT.setdefault(job[1], {})[str(job[2])] = {
                "max_med": float(np.median(mx)), "max_p90": float(np.percentile(mx, 90)),
                "dep": float(np.mean([r["dep"] for r in res])),
                "exit": float(np.mean([r["exit"] for r in res])),
                "rms": float(np.mean([r["rms"] for r in res]))}
        else:
            KF[f"{job[1]} gamma={job[2]}"] = res
    CL = {}
    for m, rows in full.items():
        d = {k: [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))] for k in rows[0]}
        d["n"] = len(rows)
        d["n_exit"] = int(sum(r["completed"] < 1 for r in rows))
        d["n_anydep"] = int(sum(r["anydep"] for r in rows))
        CL[m] = d
    json.dump({"CL": CL, "OUT": OUT, "KF": KF, "trace": trace, "labels": LAB},
              open("results_cl.json", "w"))
    print(f"done in {time.time() - t0:.0f} s")
    for m, d in CL.items():
        print(f"{LAB[m]:8s} RMS {d['rms'][0]:.3f}+-{d['rms'][1]:.3f} m  max {d['max'][0]:.2f} m  "
              f"departures {d['n_anydep']}/{d['n']}  road exits {d['n_exit']}/{d['n']}")
    for m, dd in OUT.items():
        print(LAB[m], {k: (round(v["max_med"], 2), f"{100*v['dep']:.0f}%") for k, v in dd.items()})
