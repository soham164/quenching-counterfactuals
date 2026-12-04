"""Process downloaded CAMELS simulations into small .npz files (and optionally delete the raw files).

Expected raw layout:   ROOT/<SET>/<SIM>/tree.hdf5  and  ROOT/<SET>/<SIM>/groups_056.hdf5 ... groups_090.hdf5
Example:
  python experiments\\process_sims.py --root C:\\Users\\soham\\Documents\\camels_data --set BE --sims BE_0 BE_1
"""
import sys, os, argparse, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfq import data_camels as dc

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--set", required=True, help="e.g. BE, 1P, CV, SB28")
ap.add_argument("--sims", nargs="+", required=True)
ap.add_argument("--out", default="processed")
ap.add_argument("--snaps-in", type=int, nargs="+", default=[56, 58, 60, 62, 64, 66, 68, 70, 72])
ap.add_argument("--final", type=int, default=90)
ap.add_argument("--mstar-min", type=float, default=1e9)
ap.add_argument("--ssfr", type=float, default=1e-11)
ap.add_argument("--max-count-mismatch", type=float, default=0.02, help="skip a sim if tree rows and catalogue counts differ by more than this fraction")
ap.add_argument("--identity", action="store_true", help="mock data: tree and file snapshot numbers identical")
ap.add_argument("--delete-raw", action="store_true", help="delete tree.hdf5/groups_*.hdf5 after a successful save")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SM = None if a.identity else dc.TNG34_MAP
need = list(a.snaps_in) + [a.final]

for sim in a.sims:
    d = os.path.join(a.root, a.set, sim)
    missing = [f for f in ["tree.hdf5"] + [f"groups_{s:03d}.hdf5" for s in need] if not os.path.exists(os.path.join(d, f))]
    if missing:
        print(f"[{sim}] SKIPPED, missing files: {missing}")
        continue
    tree = dc.read_tree(os.path.join(d, "tree.hdf5"))
    cats = {s: dc.read_catalog(os.path.join(d, f"groups_{s:03d}.hdf5")) for s in need}
    cons = dc.consistency_check(tree, cats, SM)
    worst = max(r["median_abs_dex"] for r in cons.values())
    cnt = dc.count_check(tree, cats, SM)
    maxdiff = max(abs(r["tree_rows"] - r["catalogue_subhalos"]) / r["catalogue_subhalos"] for r in cnt.values())
    if worst > 0.1 or maxdiff > a.max_count_mismatch:
        print(f"[{sim}] SKIPPED: alignment check failed (median dex {worst:.3f}, count mismatch {maxdiff:.3f})")
        continue
    b, y, meta, rep = dc.build_tree_batch(tree, cats, a.snaps_in, a.final, np.zeros(1), a.mstar_min, a.ssfr, snap_map=SM)
    path = os.path.join(a.out, f"{a.set}_{sim}.npz")
    np.savez_compressed(path, y=y, **b, **meta)
    print(f"[{sim}] saved {path}: N={len(y)} quenched={rep['quenched_fraction']:.3f} "
          f"dropped={rep['n_dropped_broken_chain']} (median mass-mismatch {worst:.4f} dex)")
    if a.delete_raw:
        for f in glob.glob(os.path.join(d, "groups_*.hdf5")) + [os.path.join(d, "tree.hdf5")]:
            os.remove(f)
        print(f"[{sim}] raw files deleted")