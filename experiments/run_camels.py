"""Train on processed LH sims and validate counterfactual effects against the 1P sims (population level).

  python experiments\\run_camels.py --dir C:\\Users\\soham\\pp2\\processed ^
      --lh-params C:\\Users\\soham\\Documents\\camels_data\\params\\CosmoAstroSeed_IllustrisTNG_L25n256_LH.txt ^
      --p1-params C:\\Users\\soham\\Documents\\camels_data\\params\\CosmoAstroSeed_IllustrisTNG_L25n256_1P.txt
"""
import sys, os, re, glob, json, time, argparse, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", category=RuntimeWarning)
import numpy as np
from cfq import data_camels as dc
from cfq import evaluation as ev
from cfq import params as pr
from cfq.model import Config, fit_ensemble
from _select import q_bin, DM_BINS

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="processed")
ap.add_argument("--lh-params", required=True)
ap.add_argument("--lh-columns", default="", help="comma list of LH column names in file order, if the file has no header")
ap.add_argument("--p1-params", default="")
ap.add_argument("--dm-min", type=float, default=6.3e10)
ap.add_argument("--baseline", default="1P", choices=["1P", "BE"], help="reference for measured shifts: the 1P fiducial (same ICs as the steps; default) or the BE mean")
ap.add_argument("--members", type=int, default=3)
ap.add_argument("--epochs", type=int, default=25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="camels_pilot.json")
ap.add_argument("--save-models", default="", help="pickle the trained models here so paired_validation.py can reuse them")
a = ap.parse_args()
t0 = time.time()
log = lambda *s: print(f"[{time.time()-t0:6.0f}s]", *s, flush=True)
KEYS = ["main_x", "main_dt", "sec_x", "sec_e", "sec_m"]


def load_sel(files, theta_of):
    parts = {k: [] for k in KEYS + ["theta", "y", "sim", "mdm", "cen"]}
    for i, f in enumerate(files):
        d = np.load(f)
        m = d["mdm_cut"] >= a.dm_min
        th = theta_of(f)
        if th is None:
            continue
        for k in KEYS:
            parts[k].append(d[k][m])
        n = int(m.sum())
        parts["theta"].append(np.tile(th, (n, 1)).astype(np.float32))
        parts["y"].append(d["y"][m]); parts["sim"].append(np.full(n, i)); parts["mdm"].append(d["mdm_cut"][m])
        parts["cen"].append(d["central_cut"][m])
    return {k: np.concatenate(v) for k, v in parts.items() if v}


def sim_name(f, setname):
    return os.path.basename(f)[len(setname) + 1:-4]


# ---------------------------------------------------------------- LH parameters
header, rows = pr.read_param_table(a.lh_params, prefix="LH")
ncols = len(next(iter(rows.values())))
idx, names = pr.match_columns(header, ncols, a.lh_columns.split(",") if a.lh_columns else None)
theta_lh, lo, hi = pr.theta_from_table(rows, idx)
log("LH parameter columns used (slot <- file column, min..max over file):")
for s, i, l, h in zip(pr.SLOTS, idx, lo, hi):
    log(f"   {s:8s} <- {names[i]:12s}  {l:.4g} .. {h:.4g}")
files = sorted(glob.glob(os.path.join(a.dir, "LH_*.npz")), key=lambda f: int(re.findall(r"(\d+)\.npz", f)[0]))
data = load_sel(files, lambda f: theta_lh.get(sim_name(f, "LH")))
S = len(np.unique(data["sim"]))
log(f"{S} LH sims, {len(data['y'])} selected galaxies, quenched fraction {data['y'].mean():.3f}")
if S < 8:
    log("WARNING: very few simulations -- this is a pipeline test, not a result")

# ---------------------------------------------------------------- split by simulation
rng = np.random.default_rng(a.seed)
sims = rng.permutation(np.unique(data["sim"]))
nv = max(1, round(0.15 * S)); nt = max(1, round(0.15 * S))
split = {"val": sims[:nv], "test": sims[nv:nv + nt], "train": sims[nv + nt:]}
sel = lambda s: np.isin(data["sim"], split[s])
pick = lambda s: {k: v[sel(s)] for k, v in data.items() if k in KEYS + ["theta"]}
tr, va, te = pick("train"), pick("val"), pick("test")
ytr, yva, yte = data["y"][sel("train")], data["y"][sel("val")], data["y"][sel("test")]
log(f"split by simulation: train {len(split['train'])}  val {len(split['val'])}  test {len(split['test'])} sims")
R = dict(args=vars(a), n_sims=int(S), n_gal=int(len(data["y"])), parameter_columns={s: names[i] for s, i in zip(pr.SLOTS, idx)})

# ---------------------------------------------------------------- models
full_mask = (1,) * dc.F
ic_mask = tuple(1 if c in (dc.LMH, dc.CEN) else 0 for c in range(dc.F))     # theta-independent covariates (ENV excluded: built from stellar masses)
ens_full = fit_ensemble(tr, ytr, va, yva, Config(epochs=a.epochs, col_mask=full_mask), a.members, a.seed, boot_groups=data["sim"][sel("train")])
log("graph ensemble (full history + theta) trained")
ens_ic = fit_ensemble(tr, ytr, va, yva, Config(epochs=a.epochs, col_mask=ic_mask), a.members, a.seed + 100, boot_groups=data["sim"][sel("train")])
log("graph ensemble (halo-level covariates + theta; total-effect model) trained")
ens_nosec = fit_ensemble(tr, ytr, va, yva, Config(epochs=a.epochs, col_mask=ic_mask, use_sec=False), max(a.members // 2, 2), a.seed + 200, boot_groups=data["sim"][sel("train")])
log("control: halo-level graph WITHOUT merger side-branches trained")
gbt = ev.Tabular("gbt", "summary").fit(tr, ytr)
gbt_h = ev.Tabular("gbt", "halo").fit(tr, ytr)
mlp_h = ev.Tabular("mlp", "halo").fit(tr, ytr)
R["factual_test"] = {"graph_full": ev.clf_metrics(ens_full.proba(te), yte), "graph_halo_only": ev.clf_metrics(ens_ic.proba(te), yte),
                     "graph_halo_no_mergers": ev.clf_metrics(ens_nosec.proba(te), yte), "gbt_summary": ev.clf_metrics(gbt.proba(te), yte),
                     "gbt_halo": ev.clf_metrics(gbt_h.proba(te), yte), "mlp_halo": ev.clf_metrics(mlp_h.proba(te), yte)}
for k, v in R["factual_test"].items():
    log("test", k, {kk: round(vv, 3) for kk, vv in v.items()})

if a.save_models:
    import pickle
    # Save only model parameters (numpy arrays), not the Model objects with lambdas
    save_dict = dict(
        graph_TE_params=[m.params for m in ens_ic.models] if hasattr(ens_ic, 'models') else [],
        graph_TE_scaler=ens_ic.models[0].scaler if hasattr(ens_ic, 'models') and ens_ic.models else None,
        graph_TE_nomergers_params=[m.params for m in ens_nosec.models] if hasattr(ens_nosec, 'models') else [],
        graph_TE_nomergers_scaler=ens_nosec.models[0].scaler if hasattr(ens_nosec, 'models') and ens_nosec.models else None,
        graph_DE_params=[m.params for m in ens_full.models] if hasattr(ens_full, 'models') else [],
        graph_DE_scaler=ens_full.models[0].scaler if hasattr(ens_full, 'models') and ens_full.models else None,
        gbt_summary=gbt,
        gbt_halo=gbt_h,
        mlp_halo=mlp_h,
        meta=dict(dm_min=a.dm_min, members=a.members, epochs=a.epochs)
    )
    pickle.dump(save_dict, open(a.save_models, "wb"))
    log("models saved to", a.save_models)

# ---------------------------------------------------------------- counterfactual validation vs 1P (population level)
be_files = sorted(glob.glob(os.path.join(a.dir, "BE_*.npz")))
p1_files = sorted(glob.glob(os.path.join(a.dir, "1P_*.npz")))
fid_files = [f for f in p1_files if re.search(r"1P_p\d+_0\.npz$", f)]            # fiducial copies (1P_pX_0): identical simulation
if a.p1_params and len(be_files) >= 3 and p1_files:
    h1, rows1 = pr.read_param_table(a.p1_params, prefix="1P")
    th1, _, _ = pr.theta_from_table(rows1, list(range(6)), ranges=pr.PRIOR_1P)
    fid = th1.get("1P_0", th1.get("1P_p1_0"))             # the fiducial sim is stored as 1P_p1_0 in the parameter file
    if not pr.verify_1p_header(h1):
        log("1P validation SKIPPED: the 1P file header is not the expected p1..p6 order:", (h1 or [])[:8])
    elif fid is None or np.abs(fid - 0.5).max() > 0.03:
        log("1P validation SKIPPED: the fiducial row does not normalise to ~0.5 in all six slots (units wrong):", None if fid is None else np.round(fid, 3))
    else:
        use_1p = a.baseline == "1P" and len(fid_files) > 0
        pop_files = [fid_files[0]] if use_1p else be_files             # factual population: same ICs as the steps if possible
        pop = load_sel(pop_files, lambda f: fid)
        fid_th = np.tile(fid, (len(pop["y"]), 1)).astype(np.float32)
        qbe = {b[0]: np.array([q_bin(np.load(f), a.dm_min, b[1], b[2])[0] for f in be_files]) for b in DM_BINS}
        sd = {k: max(np.nanstd(v, ddof=1), 0.005) for k, v in qbe.items() if not np.all(np.isnan(v))}   # chaos noise per sim (BE)
        if use_1p:
            dfid = np.load(fid_files[0])
            base = {k: (q_bin(dfid, a.dm_min, lo_, hi_)[0], sd[k] * np.sqrt(2)) for k, lo_, hi_ in DM_BINS if k in sd}
            log(f"baseline: 1P fiducial ({os.path.basename(fid_files[0])}), N(sel)={q_bin(dfid, a.dm_min)[1]}; noise = BE sigma x sqrt2")
        else:
            base = {k: (np.nanmean(qbe[k]), sd[k] * np.sqrt(1 + 1 / len(be_files))) for k in sd}
            log(f"baseline: BE mean over {len(be_files)} sims")
        lm = np.log10(np.maximum(pop["mdm"], 1.0))
        models = {"graph_TE": ens_ic, "graph_TE_nomergers": ens_nosec, "gbt_summary": gbt, "gbt_halo": gbt_h, "mlp_halo": mlp_h, "graph_DE": ens_full}
        rows_out = []
        print(f"\n{'sim':10s} {'param':7s} {'bin':13s} {'measured (z)':>15s} " + " ".join(f"{k:>11s}" for k in models))
        for f in p1_files:
            nm = sim_name(f, "1P")
            m = re.match(r"1P_p(\d+)_(n?\d)$", nm)
            if not m or int(m.group(1)) > 6 or nm not in th1 or m.group(2) == "0":
                continue                                           # skip fiducial copies and parameters outside the 6-d model
            thp = np.tile(th1[nm], (len(pop["y"]), 1)).astype(np.float32)
            dp, dm_ = {}, {}
            for k, mod in models.items():
                if hasattr(mod, "proba_all"):
                    dd = mod.proba_all(pop, thp) - mod.proba_all(pop, fid_th)
                else:
                    dd = (mod.proba(pop, thp) - mod.proba(pop, fid_th))[None]
                dp[k] = dd
            d1 = np.load(f)
            for (bn, lo_, hi_) in DM_BINS:
                if bn not in base:
                    continue
                qb, nb = q_bin(d1, a.dm_min, lo_, hi_)
                mk = np.ones(len(lm), bool) if lo_ is None else (lm >= lo_) & (lm < hi_)
                if mk.sum() < 5 or np.isnan(qb):
                    continue
                dq = qb - base[bn][0]; z = dq / base[bn][1]
                r = dict(sim=nm, param=pr.SLOTS[int(m.group(1)) - 1], p=int(m.group(1)), bin=bn, measured=float(dq), z=float(z))
                for k in models:
                    r[k] = float(dp[k][:, mk].mean())
                r["graph_TE_std"] = float(dp["graph_TE"][:, mk].mean(1).std())
                rows_out.append(r)
                print(f"{nm:10s} {r['param']:7s} {bn:13s} {dq:+7.3f} ({z:+5.1f}) " + " ".join(f"{r[k]:+11.3f}" for k in models))
        R["validation_vs_1P"] = rows_out
        if len(rows_out) >= 3:
            groups = {"all six parameters": lambda r: True, "astrophysical only (p3-p6)": lambda r: r["p"] >= 3,
                      "cosmology only (p1,p2)": lambda r: r["p"] <= 2}
            R["validation_summary"] = {}
            for gname, keep in groups.items():
                rr = [r for r in rows_out if keep(r)]
                if len(rr) < 3:
                    continue
                M = np.array([r["measured"] for r in rr]); sg = np.abs([r["z"] for r in rr]) > 3
                nsims = len({r["sim"] for r in rr})
                log(f"--- {gname}: {len(rr)} rows from {nsims} independent step simulations, {int(sg.sum())} significant (|z|>3)  [bins nest inside 'all']")
                R["validation_summary"][gname] = {}
                for k in models:
                    P = np.array([r[k] for r in rr])
                    slope = float((M * P).sum() / max((P * P).sum(), 1e-12))
                    sign = float((np.sign(P[sg]) == np.sign(M[sg])).mean()) if sg.any() else float("nan")
                    R["validation_summary"][gname][k] = dict(mae=float(np.abs(M - P).mean()), mae_significant=float(np.abs(M - P)[sg].mean()) if sg.any() else float("nan"),
                                                            slope_measured_over_predicted=slope, sign_agreement_significant=sign, n_rows=len(rr), n_independent_sims=nsims)
                    log(f"    {k:19s} MAE={np.abs(M-P).mean():.3f}  slope(meas/pred)={slope:5.2f}  sign-agree(|z|>3)={sign:.2f}")
else:
    log("1P validation skipped (need --p1-params, >=3 processed BE sims and processed 1P_p1..p6 sims)")
json.dump(R, open(a.out, "w"), indent=1)
log("saved", a.out)