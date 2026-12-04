"""End-to-end validation on the synthetic universe (ground-truth counterfactuals known).

python experiments/run_synthetic.py --boxes 160 --halos 300 --members 5 --out results/synthetic.json
"""
import sys, json, time, argparse
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfq import synthetic as sy
from cfq import evaluation as ev
from cfq.model import Config, fit_ensemble

ap = argparse.ArgumentParser()
ap.add_argument("--boxes", type=int, default=160)
ap.add_argument("--halos", type=int, default=300)
ap.add_argument("--members", type=int, default=5)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--ntest", type=int, default=1500)
ap.add_argument("--mc", type=int, default=48)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="results/synthetic.json")
a = ap.parse_args()
t0 = time.time()
log = lambda *s: print(f"[{time.time()-t0:6.0f}s]", *s, flush=True)
R = dict(args=vars(a))
NAMES = ["A_SN", "A_AGN", "eps_SF"]

# --------------------------------------------------------------------------- data
tr, ytr, btr, mtr = sy.run_boxes(a.boxes, a.halos, a.seed + 1)
va, yva, _, _ = sy.run_boxes(max(a.boxes // 8, 8), a.halos, a.seed + 2)
te, yte, _, _ = sy.run_boxes(max(a.boxes // 8, 8), a.halos, a.seed + 3)
log("data", len(ytr), "train gal; quenched frac", float(ytr.mean()))

# --------------------------------------------------------------------------- factual prediction
full_mask = (1,) * sy.F
ic_mask = tuple(1 if c in (sy.LMH, sy.ENV, sy.CEN) else 0 for c in range(sy.F))   # theta-independent
cfg = Config(epochs=a.epochs, col_mask=full_mask)
cfg_ic = Config(epochs=a.epochs, col_mask=ic_mask)
cfg_spine = Config(epochs=a.epochs, col_mask=full_mask, use_sec=False)

ens = fit_ensemble(tr, ytr, va, yva, cfg, a.members, a.seed, boot_groups=btr)
log("graph ensemble trained")
ens_ic = fit_ensemble(tr, ytr, va, yva, cfg_ic, a.members, a.seed + 100, boot_groups=btr)
log("IC-only (total-effect) ensemble trained")
ens_spine = fit_ensemble(tr, ytr, va, yva, cfg_spine, max(a.members // 2, 2), a.seed + 200, boot_groups=btr)
log("spine-only ablation trained")
base = {"logreg_summary": ev.Tabular("logreg", "summary").fit(tr, ytr),
        "gbt_summary": ev.Tabular("gbt", "summary").fit(tr, ytr),
        "gbt_final_only": ev.Tabular("gbt", "final").fit(tr, ytr)}
R["factual"] = {"graph_ens": ev.clf_metrics(ens.proba(te), yte),
                "graph_spine_only": ev.clf_metrics(ens_spine.proba(te), yte),
                "IC_only(total model)": ev.clf_metrics(ens_ic.proba(te), yte)}
for k, m in base.items():
    R["factual"][k] = ev.clf_metrics(m.proba(te), yte)
for k, v in R["factual"].items():
    log("factual", k, {kk: round(vv, 3) for kk, vv in v.items()})

# --------------------------------------------------------------------------- counterfactual test box
rng = np.random.default_rng(a.seed + 99)
ics = sy.make_ics(a.ntest, rng)
nz_f = sy.make_noise(a.ntest, rng)
mass_edges = np.array([10.6, 11.4, 12.2, 13.0, 13.4001])
logmh = ics.logmh[:, -1]


def protocol(name, theta0, step_fn):
    out = {}
    sim = sy.simulate(ics, nz_f, theta0, theta0)
    d = sy.to_inputs(sim, theta0)
    est_direct_all, est_total_all = [], []
    for i, nm in enumerate(NAMES):
        th1 = theta0.copy()
        th1[:, i] = step_fn(theta0[:, i])
        # ---- ground truth
        p0d, p1d = ev.mc_truth(ics, theta0, th1, "direct", nz_f, a.mc, a.seed + 10 + i)
        p0t, p1t = ev.mc_truth(ics, theta0, th1, "total", None, a.mc, a.seed + 20 + i)
        dd_true, dt_true = p1d - p0d, p1t - p0t
        # ---- estimates
        dd = ens.delta(d, theta0, th1)                      # [K,N]  direct (history fixed)
        dt = ens_ic.delta(d, theta0, th1)                   # total
        dd_s = ens_spine.delta(d, theta0, th1)
        r = dict(
            direct=ev.delta_metrics(dd.mean(0), dd_true),
            total=ev.delta_metrics(dt.mean(0), dt_true),
            mediated=ev.delta_metrics(dt.mean(0) - dd.mean(0), dt_true - dd_true),
            direct_spine_only=ev.delta_metrics(dd_s.mean(0), dd_true),
            direct_cov90=ev.interval_coverage(dd, dd_true),
            total_cov90=ev.interval_coverage(dt, dt_true))
        for kname in ("gbt_summary", "logreg_summary", "gbt_final_only"):
            b = base[kname]
            r["direct_" + kname] = ev.delta_metrics(b.proba(d, th1) - b.proba(d, theta0), dd_true)
        # attribution by halo mass (|delta|)
        r["A_by_mass_true_direct"] = ev.binned_attribution(dd_true, logmh, mass_edges).tolist()
        r["A_by_mass_est_direct"] = ev.binned_attribution(dd.mean(0), logmh, mass_edges).tolist()
        r["A_by_mass_true_total"] = ev.binned_attribution(dt_true, logmh, mass_edges).tolist()
        r["A_by_mass_est_total"] = ev.binned_attribution(dt.mean(0), logmh, mass_edges).tolist()
        r["A_global"] = dict(true_direct=float(np.abs(dd_true).mean()), est_direct=float(np.abs(dd.mean(0)).mean()),
                             true_total=float(np.abs(dt_true).mean()), est_total=float(np.abs(dt.mean(0)).mean()))
        # ---- real-protocol check: paired simulation with independent chaos noise, population level
        nz_a, nz_b = sy.make_noise(a.ntest, rng), sy.make_noise(a.ntest, rng)
        ya = sy.simulate(ics, nz_a, theta0, theta0)["y"]
        yb = sy.simulate(ics, nz_b, th1, th1)["y"]
        idx = np.digitize(logmh, mass_edges) - 1
        paired = [float((yb - ya)[idx == b].mean()) for b in range(4)]
        model = [float(dt.mean(0)[idx == b].mean()) for b in range(4)]
        r["paired_sim_by_mass"] = paired
        r["model_total_by_mass"] = model
        r["paired_vs_model_corr"] = float(np.corrcoef(paired, model)[0, 1]) if np.std(paired) > 0 else float("nan")
        out[nm] = r
        log(f"{name}/{nm}: direct r={r['direct']['pearson']:.2f} slope={r['direct']['calib_slope']:.2f} | "
            f"total r={r['total']['pearson']:.2f} | gbt direct r={r['direct_gbt_summary']['pearson']:.2f} | "
            f"spine r={r['direct_spine_only']['pearson']:.2f}")
    return out


th_fid = np.full((a.ntest, 3), 0.5)
R["protocol_1P_fiducial"] = protocol("1P", th_fid, lambda v: np.full_like(v, 0.9))
th_rand = rng.uniform(0.2, 0.8, (a.ntest, 3))
R["protocol_random_theta"] = protocol("rand", th_rand, lambda v: np.clip(v + np.where(v < 0.5, 0.3, -0.3), 0, 1))

# --------------------------------------------------------------------------- cross-code transfer
trB, ytrB, _, mB = sy.run_boxes(max(a.boxes // 4, 20), a.halos, a.seed + 7, code="B")
R["transfer_A_to_B"] = {"graph_ens": ev.clf_metrics(ens.proba(trB), ytrB),
                        "gbt_summary": ev.clf_metrics(base["gbt_summary"].proba(trB), ytrB)}
sdA = ens.proba_all(te).std(0).mean()
sdB = ens.proba_all(trB).std(0).mean()
R["transfer_A_to_B"]["ensemble_disagreement_A"] = float(sdA)
R["transfer_A_to_B"]["ensemble_disagreement_B"] = float(sdB)
# true attribution differs between codes?
simA = sy.simulate(ics, nz_f, th_fid, th_fid, "A")
attr = {}
for code in ("A", "B"):
    attr[code] = {}
    for i, nm in enumerate(NAMES):
        th1 = th_fid.copy(); th1[:, i] = 0.9
        p0, p1 = ev.mc_truth(ics, th_fid, th1, "total", None, a.mc, 5, code)
        attr[code][nm] = float(np.abs(p1 - p0).mean())
R["true_total_attribution_by_code"] = attr
log("transfer", R["transfer_A_to_B"]); log("attr by code", attr)

json.dump(R, open(a.out, "w"), indent=1)
log("saved", a.out)
