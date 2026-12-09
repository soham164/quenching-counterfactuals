"""Process ONE downloaded CAMELS simulation folder -> small .npz (shared by process_sims.py and fetch_and_process.py)."""
from __future__ import annotations
import os, glob
import numpy as np
from . import data_camels as dc


def required_files(snaps_in, snap_final):
    return ["tree.hdf5"] + [f"groups_{s:03d}.hdf5" for s in list(snaps_in) + [snap_final]]


def process_sim(root, setname, sim, out, snaps_in, snap_final, mstar_min=0.0, ssfr=1e-11, label_floor=1e9,
                identity=False, max_count_mismatch=0.05, delete_raw=False, log=print) -> dict:
    """Returns dict(status='saved'|'skipped', reason=..., n=..., quenched=...)."""
    d = os.path.join(root, setname, sim)
    sm = None if identity else dc.TNG34_MAP
    need = list(snaps_in) + [snap_final]
    missing = [f for f in required_files(snaps_in, snap_final) if not os.path.exists(os.path.join(d, f))]
    if missing:
        log(f"[{sim}] SKIPPED, missing files: {missing}")
        return dict(status="skipped", reason=f"missing {missing}")
    tree = dc.read_tree(os.path.join(d, "tree.hdf5"))
    cats = {s: dc.read_catalog(os.path.join(d, f"groups_{s:03d}.hdf5")) for s in need}
    cons = dc.consistency_check(tree, cats, sm)
    worst = max(r["median_abs_dex"] for r in cons.values())
    cnt = dc.count_check(tree, cats, sm)
    maxdiff = max(abs(r["tree_rows"] - r["catalogue_subhalos"]) / r["catalogue_subhalos"] for r in cnt.values())
    if not (worst <= 0.1) or maxdiff > max_count_mismatch:
        log(f"[{sim}] SKIPPED: alignment check failed (median dex {worst:.3f}, count mismatch {maxdiff:.3f})")
        return dict(status="skipped", reason="alignment check failed")
    b, y, meta, rep = dc.build_tree_batch(tree, cats, snaps_in, snap_final, np.zeros(1), mstar_min, ssfr,
                                          snap_map=sm, label_floor=label_floor)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{setname}_{sim}.npz")
    np.savez_compressed(path, y=y, **b, **meta)
    log(f"[{sim}] saved {path}: N={len(y)} quenched={rep['quenched_fraction']:.3f} "
        f"dropped={rep['n_dropped_broken_chain']} (median mass-mismatch {worst:.4f} dex, count mismatch {maxdiff:.3f})")
    if delete_raw:
        delete_raw_files(d)
        log(f"[{sim}] raw files deleted")
    return dict(status="saved", n=len(y), quenched=rep["quenched_fraction"], path=path)


def delete_raw_files(d):
    for f in glob.glob(os.path.join(d, "groups_*.hdf5")) + [os.path.join(d, "tree.hdf5")]:
        if os.path.exists(f):
            os.remove(f)
    try:
        os.rmdir(d)          # only succeeds if empty
    except OSError:
        pass