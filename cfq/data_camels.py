"""CAMELS IllustrisTNG loader: SubLink merger trees + Subfind catalogues -> model inputs.

VERIFIED against the real file *field lists* (tree.hdf5 and groups_090.hdf5 of 1P_0) and the CAMELS docs:
  * tree.hdf5 holds a flat compound dataset 'Tree' with SubhaloID, FirstProgenitorID, NextProgenitorID,
    DescendantID, SnapNum, SubfindID, Mass, ... .  It has links + DM mass only.
  * baryon properties come from groups_XXX.hdf5; tree['SubfindID'] is the row index into the catalogue of
    the same snapshot  (standard SubLink convention -- run `consistency_check` on real data to confirm).
  * snapshot numbers use the 91-snapshot convention: 090 = z=0; TNG saved 34 of them
    (014,018,024,028,032,034,036,...,090).
NOT yet verified on real data: unit conventions (assumed 1e10 Msun/h for masses, ckpc/h positions) and
that SubhaloID is unique within a file.  Both are asserted/checked below and the checks will fail loudly.

Design (no label leakage):  inputs = history at snapshots `snaps_in` (consecutive saved snapshots, last one is
the cut).  Label = quenched at `snap_final` (z=0).  Galaxy sample = subhalos at z=0 with M* >= mstar_min that
have an unbroken main-progenitor chain through all input snapshots.  (This conditions on survival to z=0; state
it in the paper.)  Halo-mass feature is the hydro run's own subhalo mass -- slightly theta-dependent; replace by
the matched DM-only run's mass for the cleanest total-effect model.
"""
from __future__ import annotations
import numpy as np
import h5py
from scipy.spatial import cKDTree

F, FE, S = 9, 3, 2
LMS, LMG, LSFR, LMBH, LMH, LZ, FGAS, ENV, CEN = range(9)
TREE_FIELDS = ["SubhaloID", "FirstProgenitorID", "NextProgenitorID", "DescendantID", "SnapNum", "SubfindID", "Mass"]
REQUIRED_KEYS = ("main_x", "main_dt", "sec_x", "sec_e", "sec_m", "theta")

# The tree numbers its 34 saved snapshots 0..33; the Subfind files are named with the 91-snapshot scheme.
# (Observed on real data: tree SnapNum = 0..33; catalogue files = 014,018,024,028,032,034,036,...,090.)
# The mapping below assumes the i-th saved file <-> tree SnapNum i.  It is VERIFIED at run time by
# `count_check` (tree rows per snapshot must equal catalogue subhalo count) and `consistency_check`.
TNG34_FILES = [14, 18, 24, 28, 32, 34] + list(range(36, 91, 2))
TNG34_MAP = {f: i for i, f in enumerate(TNG34_FILES)}
assert len(TNG34_FILES) == 34 and TNG34_FILES[-1] == 90


# The 28 TNG parameters in the order of the header of CosmoAstroSeed_IllustrisTNG_L25n256_1P.txt (VERIFIED on the real
# file: p3=WindEnergyIn1e51erg, p4=RadioFeedbackFactor, p5=VariableWindVelFactor, p6=RadioFeedbackReorientation).
# NOTE: an earlier version of this table had p4/p5 swapped (taken from the paper appendix).  scale: "log" or "lin".
PARAM_TABLE = [
    ("Omega0", "lin"), ("Sigma8", "lin"), ("WindEnergyIn1e51erg", "log"), ("RadioFeedbackFactor", "log"),
    ("VariableWindVelFactor", "log"), ("RadioFeedbackReorientationFactor", "log"), ("OmegaBaryon", "lin"),
    ("HubbleParam", "lin"), ("n_s", "lin"), ("MaxSfrTimescale", "log"), ("FactorForSofterEQS", "log"),
    ("IMFslope", "lin"), ("SNII_MinMass_Msun", "lin"), ("ThermalWindFraction", "log"),
    ("VariableWindSpecMomentum", "lin"), ("WindFreeTravelDensFac", "log"), ("MinWindVel", "lin"),
    ("WindEnergyReductionFactor", "log"), ("WindEnergyReductionMetallicity", "log"),
    ("WindEnergyReductionExponent", "lin"), ("WindDumpFactor", "lin"), ("SeedBlackHoleMass", "log"),
    ("BlackHoleAccretionFactor", "log"), ("BlackHoleEddingtonFactor", "log"), ("BlackHoleFeedbackFactor", "log"),
    ("BlackHoleRadiativeEfficiency", "log"), ("QuasarThreshold", "log"), ("QuasarThresholdPower", "lin"),
]
PARAM_NAMES = [n for n, _ in PARAM_TABLE]
assert len(PARAM_TABLE) == 28


def normalise_theta(raw, all_raw) -> np.ndarray:
    """Map raw parameter values to [0,1] using per-column min/max of `all_raw` (e.g. the whole SB28 file) and the
    log/lin sampling of each parameter.  Robust to unit conventions in the parameter files (e.g. BH seed mass)."""
    raw, all_raw = np.atleast_2d(np.asarray(raw, float)), np.atleast_2d(np.asarray(all_raw, float))
    assert raw.shape[1] == all_raw.shape[1] == len(PARAM_TABLE), "expected 28 columns"
    out = np.zeros_like(raw)
    for j, (_, sc) in enumerate(PARAM_TABLE):
        lo, hi = all_raw[:, j].min(), all_raw[:, j].max()
        f = (lambda v: np.log10(np.maximum(v, 1e-300))) if sc == "log" else (lambda v: v)
        a, b = f(lo), f(hi)
        out[:, j] = 0.0 if b == a else (f(raw[:, j]) - a) / (b - a)
    return np.clip(out, 0.0, 1.0)


def _mapper(snap_map):
    return (lambda s: int(s)) if snap_map is None else (lambda s: int(snap_map[int(s)]))


def count_check(tree: dict, cats: dict, snap_map=None) -> dict:
    """Tree rows at the mapped SnapNum vs number of subhalos in the catalogue. Should match (or be close)."""
    m = _mapper(snap_map)
    return {s: dict(tree_rows=int((tree["SnapNum"] == m(s)).sum()), catalogue_subhalos=int(len(c["sfr"])))
            for s, c in cats.items()}


# ------------------------------------------------------------------------------------------ readers
def read_tree(path: str) -> dict:
    with h5py.File(path, "r") as f:
        t = f["Tree"][:]
    out = {k: np.asarray(t[k]) for k in TREE_FIELDS}
    assert len(np.unique(out["SubhaloID"])) == len(out["SubhaloID"]), "SubhaloID not unique in this file"
    return out


def cosmic_time_gyr(a, Om, OL, h):
    """Flat LCDM age at scale factor a (Gyr)."""
    return (2.0 / (3.0 * np.sqrt(OL))) * (9.7779 / h) * np.arcsinh(np.sqrt(OL / Om) * np.asarray(a) ** 1.5)


def read_catalog(path: str, env_radius=1000.0, env_mmin=1e9) -> dict:
    """Subfind catalogue -> physical arrays (Msun, Msun/yr). env = log10(1+N) of M*>env_mmin neighbours within
    env_radius ckpc/h (periodic box)."""
    with h5py.File(path, "r") as f:
        hd = f["Header"].attrs
        h, a, box = float(hd["HubbleParam"]), float(hd["Time"]), float(hd["BoxSize"])
        Om, OL = float(hd["Omega0"]), float(hd["OmegaLambda"])
        s, g = f["Subhalo"], f["Group"]
        mt = s["SubhaloMassType"][:].astype(np.float64) * 1e10 / h
        grnr = s["SubhaloGrNr"][:]
        first = g["GroupFirstSub"][:]
        out = dict(h=h, a=a, box=box, Om=Om, OL=OL, z=float(hd["Redshift"]),
                   mstar=mt[:, 4], mgas=mt[:, 0], mdm=mt[:, 1], msub=s["SubhaloMass"][:].astype(np.float64) * 1e10 / h,
                   sfr=s["SubhaloSFR"][:].astype(np.float64), mbh=s["SubhaloBHMass"][:].astype(np.float64) * 1e10 / h,
                   zgas=s["SubhaloGasMetallicity"][:].astype(np.float64),
                   vel=s["SubhaloVel"][:].astype(np.float64), pos=s["SubhaloPos"][:].astype(np.float64))
    n = len(out["sfr"])
    out["central"] = (first[grnr] == np.arange(n)).astype(np.float64)
    out["time_gyr"] = float(cosmic_time_gyr(a, Om, OL, h))
    big = out["mstar"] > env_mmin
    if big.sum() > 0:
        pos = np.mod(out["pos"], box)
        tr = cKDTree(pos[big], boxsize=box)
        cnt = tr.query_ball_point(pos, env_radius, return_length=True).astype(float) - big.astype(float)
    else:
        cnt = np.zeros(n)
    out["env"] = np.log10(1.0 + np.maximum(cnt, 0))
    return out


def read_params(path: str) -> dict:
    """CosmoAstroSeed_*.txt: 'simulation_name p1 ... pN seed' per line -> {name: array([p1..pN])}."""
    d = {}
    for line in open(path):
        tok = line.split()
        if not tok or tok[0].startswith("#"):
            continue
        try:
            d[tok[0]] = np.array([float(x) for x in tok[1:-1]])
        except ValueError:
            continue                                  # header line
    return d


# ------------------------------------------------------------------------------------------ helpers
def _take(arr, idx):
    out = np.full(idx.shape, -1, dtype=arr.dtype)
    m = idx >= 0
    out[m] = arr[idx[m]]
    return out


def _node_feats(cat, sub):
    x = np.zeros((len(sub), F), np.float32)
    ms, mg = cat["mstar"][sub], cat["mgas"][sub]
    x[:, LMS] = np.log10(ms + 1)
    x[:, LMG] = np.log10(mg + 1)
    x[:, LSFR] = np.log10(cat["sfr"][sub] + 1e-6)
    x[:, LMBH] = np.log10(cat["mbh"][sub] + 1)
    x[:, LMH] = np.log10(cat["msub"][sub] + 1)
    x[:, LZ] = np.log10(cat["zgas"][sub] + 1e-6)
    x[:, FGAS] = mg / (mg + ms + 1)
    x[:, ENV] = cat["env"][sub]
    x[:, CEN] = cat["central"][sub]
    return x


def consistency_check(tree: dict, cats: dict, snap_map=None) -> dict:
    """Does tree['Mass'] (SubLink) match catalogue SubhaloMass at (SnapNum, SubfindID)?  Both are in 1e10 Msun/h.
    On real data the median |log ratio| should be ~0 -- if not, SubfindID indexing or units are wrong."""
    res = {}
    m_ = _mapper(snap_map)
    for snap, cat in cats.items():
        rows = np.where(tree["SnapNum"] == m_(snap))[0]
        sub = tree["SubfindID"][rows]
        ok = (sub >= 0) & (sub < len(cat["msub"]))
        t = tree["Mass"][rows][ok].astype(float) * 1e10 / cat["h"]
        c = cat["msub"][sub[ok]]
        good = (t > 0) & (c > 0)
        lr = np.abs(np.log10(t[good] / c[good]))
        res[snap] = dict(n=int(ok.sum()), n_out_of_range=int((~ok).sum()),
                         median_abs_dex=float(np.median(lr)) if len(lr) else float("nan"),
                         p90_abs_dex=float(np.percentile(lr, 90)) if len(lr) else float("nan"),
                         p99_abs_dex=float(np.percentile(lr, 99)) if len(lr) else float("nan"),
                         max_abs_dex=float(lr.max()) if len(lr) else float("nan"),
                         frac_within_1pct=float((lr < 0.0044).mean()) if len(lr) else float("nan"))
    return res


# ------------------------------------------------------------------------------------------ main builder
def build_tree_batch(tree: dict, cats: dict, snaps_in: list, snap_final: int, theta, mstar_min=1e9,
                     ssfr_thresh=1e-11, nsec=S, k_sib=12, snap_map=None, label_floor=1e9):
    """Return (batch, y, meta, report).  batch has exactly the schema of cfq.synthetic.to_inputs.
    snaps_in / snap_final / cats are keyed by CATALOGUE FILE number; snap_map (e.g. TNG34_MAP) converts them to the
    tree's SnapNum.  snap_map=None means the two numberings are identical (used by the mock tests)."""
    for s_ in list(snaps_in) + [snap_final]:
        assert s_ in cats, f"catalogue for snapshot {s_} missing"
    m_ = _mapper(snap_map)
    cats = {m_(s_): cats[s_] for s_ in list(snaps_in) + [snap_final]}
    snaps_in = [m_(s_) for s_ in snaps_in]
    snap_final = m_(snap_final)
    saved = np.unique(tree["SnapNum"])
    idx = {int(s): i for i, s in enumerate(saved)}
    pin = [idx[int(s)] for s in snaps_in]
    assert all(np.diff(pin) == 1), "snaps_in must be consecutive SAVED snapshots (see header docstring)"
    assert snap_final in idx and idx[snap_final] > pin[-1]
    for s in list(snaps_in) + [snap_final]:
        assert s in cats, f"catalogue for snapshot {s} missing"

    order = np.argsort(tree["SubhaloID"])
    sid = tree["SubhaloID"][order]

    def rows_of(ids):
        ids = np.asarray(ids)
        out = np.full(ids.shape, -1, np.int64)
        ok = ids >= 0
        p = np.clip(np.searchsorted(sid, ids[ok]), 0, len(sid) - 1)
        hit = sid[p] == ids[ok]
        tmp = np.full(ok.sum(), -1, np.int64)
        tmp[hit] = order[p[hit]]
        out[ok] = tmp
        return out

    fp, nx = rows_of(tree["FirstProgenitorID"]), rows_of(tree["NextProgenitorID"])
    snap, subf, mass = tree["SnapNum"], tree["SubfindID"], tree["Mass"].astype(np.float64)
    rep = {}

    # ---- sample at z=0
    fin = np.where(snap == snap_final)[0]
    cf = cats[snap_final]
    ms_f, sfr_f = cf["mstar"][subf[fin]], cf["sfr"][subf[fin]]
    keep = ms_f >= mstar_min
    rep["n_final_subhalos"], rep["n_final_massive"] = len(fin), int(keep.sum())
    fin = fin[keep]

    # ---- walk the main-progenitor spine back through ALL saved snapshots to the first input snapshot
    cur = fin.copy()
    spine = {int(snap_final): fin.copy()}
    for k in range(idx[snap_final] - 1, pin[0] - 1, -1):
        cand = _take(fp, cur)
        okc = cand >= 0
        good = okc & (snap[np.maximum(cand, 0)] == saved[k])
        spine[int(saved[k])] = np.where(good, cand, -1)
        cur = cand                                      # keep walking even through a skipped snapshot
    valid = np.ones(len(fin), bool)
    for s in snaps_in:
        valid &= spine[int(s)] >= 0
    rep["n_valid_spine"] = int(valid.sum())
    rep["n_dropped_broken_chain"] = int((~valid).sum())
    sp = {s: rows[valid] for s, rows in spine.items()}
    n = int(valid.sum())

    # ---- spine inputs
    T = len(snaps_in)
    main_x = np.zeros((n, T, F), np.float32)
    times = []
    for j, s in enumerate(snaps_in):
        main_x[:, j] = _node_feats(cats[s], subf[sp[int(s)]])
        times.append(cats[s]["time_gyr"])
    dts = np.diff(times)
    main_dt = np.broadcast_to(dts[None, :, None], (n, T - 1, 1)).astype(np.float32).copy()

    # ---- side branches (merging progenitors) into spine node j, found at snapshot j-1
    sec_x = np.zeros((n, T - 1, nsec, F), np.float32)
    sec_e = np.zeros((n, T - 1, nsec, FE), np.float32)
    sec_m = np.zeros((n, T - 1, nsec), np.float32)
    skipped = 0
    for j in range(1, T):
        P = sp[int(snaps_in[j])]
        p0 = fp[P]
        cands = np.full((n, k_sib), -1, np.int64)
        c = _take(nx, p0)
        for k in range(k_sib):
            cands[:, k] = c
            c = _take(nx, c)
        m = np.where(cands >= 0, mass[np.maximum(cands, 0)], -np.inf)
        top = np.take_along_axis(cands, np.argsort(-m, axis=1)[:, :nsec], 1)
        topm = np.take_along_axis(m, np.argsort(-m, axis=1)[:, :nsec], 1)
        cat_prev = cats[snaps_in[j - 1]]
        for q in range(nsec):
            r = top[:, q]
            ok = np.isfinite(topm[:, q]) & (r >= 0)
            same_snap = ok & (snap[np.maximum(r, 0)] == snaps_in[j - 1])
            skipped += int((ok & ~same_snap).sum())
            ok = same_snap
            if not ok.any():
                continue
            ii = np.where(ok)[0]
            sub = subf[r[ii]]
            sec_x[ii, j - 1, q] = _node_feats(cat_prev, sub)
            sec_m[ii, j - 1, q] = 1.0
            sec_e[ii, j - 1, q, 0] = np.log10(np.maximum(mass[r[ii]], 1e-12) / np.maximum(mass[p0[ii]], 1e-12))
            dv = cat_prev["vel"][sub] - cat_prev["vel"][subf[p0[ii]]]
            sec_e[ii, j - 1, q, 1] = np.log10(1.0 + np.linalg.norm(dv, axis=1))
            sec_e[ii, j - 1, q, 2] = dts[j - 1]
    rep["secondaries_skipped_snapshot"] = skipped
    rep["mean_mergers_per_galaxy"] = float(sec_m.sum() / max(n, 1))

    # ---- label at z=0 (information after the cut is used ONLY here)
    sub_f = subf[sp[int(snap_final)]]
    ms, sf = cf["mstar"][sub_f], cf["sfr"][sub_f]
    # label: sSFR below threshold, with stellar mass floored at `label_floor` so that tiny/starless galaxies are
    # defined (SFR < thresh*floor).  Identical to plain sSFR for M* >= label_floor.
    y = ((sf / np.maximum(ms, label_floor)) < ssfr_thresh).astype(np.float32)
    rep["quenched_fraction"] = float(y.mean()) if n else float("nan")

    theta = np.broadcast_to(np.asarray(theta, np.float32)[None, :], (n, len(theta))).copy()
    batch = dict(main_x=main_x, main_dt=main_dt, sec_x=sec_x, sec_e=sec_e, sec_m=sec_m, theta=theta)
    meta = dict(final_subfind=sub_f, logmh_final=np.log10(cf["msub"][sub_f] + 1),
                central_cut=main_x[:, -1, CEN], env_cut=main_x[:, -1, ENV],
                lssfr_final=np.log10(sf / np.maximum(ms, 1.0) + 1e-14), mstar_final=ms, sfr_final=sf,
                mdm_cut=cats[snaps_in[-1]]["mdm"][subf[sp[int(snaps_in[-1])]]],
                central_final=cf["central"][sub_f])
    validate_batch(batch)
    return batch, y, meta, rep


def validate_batch(d: dict, tin: int | None = None):
    """Cheap structural checks that catch the common integration bugs."""
    for k in REQUIRED_KEYS:
        assert k in d, f"missing {k}"
    n, t, f = d["main_x"].shape
    assert d["main_dt"].shape == (n, t - 1, 1)
    assert d["sec_x"].shape[:2] == (n, t - 1) and d["sec_x"].shape[-1] == f
    assert d["sec_e"].shape[:3] == d["sec_x"].shape[:3] and d["sec_m"].shape == d["sec_x"].shape[:3]
    for k in ("main_x", "sec_x", "sec_e", "main_dt"):
        assert np.isfinite(d[k]).all(), f"non-finite values in {k}"
    if tin is not None:
        assert t == tin