"""First real-data check on ONE simulation (e.g. the 1P fiducial).

Folder must contain tree.hdf5 and groups_XXX.hdf5 for each snapshot in --snaps-in and --final.
Example (Windows):
  python experiments\\try_camels_one_sim.py --dir C:\\Users\\soham\\Documents\\camels_data
"""
import sys, os, argparse, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfq import data_camels as dc

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--snaps-in", type=int, nargs="+", default=[56, 58, 60, 62, 64, 66, 68, 70, 72])
ap.add_argument("--final", type=int, default=90)
ap.add_argument("--mstar-min", type=float, default=1e9)
ap.add_argument("--ssfr", type=float, default=1e-11)
ap.add_argument("--save", default="")
ap.add_argument("--identity", action="store_true", help="tree and file snapshot numbers are identical (mock data only)")
a = ap.parse_args()

print("reading tree ...")
tree = dc.read_tree(os.path.join(a.dir, "tree.hdf5"))
saved = np.unique(tree["SnapNum"])
print("tree SnapNum values:", saved.tolist())
print("tree rows per SnapNum:", {int(s): int((tree["SnapNum"] == s).sum()) for s in saved})
need = list(a.snaps_in) + [a.final]
cats = {}
for s in need:
    p = os.path.join(a.dir, f"groups_{s:03d}.hdf5")
    if not os.path.exists(p):
        sys.exit(f"MISSING catalogue: {p}")
    cats[s] = dc.read_catalog(p)
    print(f"  snap {s}: z={cats[s]['z']:.3f}  subhalos={len(cats[s]['sfr'])}  t={cats[s]['time_gyr']:.2f} Gyr")

SM = None if a.identity else dc.TNG34_MAP
print("\nCOUNT CHECK (tree rows at mapped snapshot vs catalogue subhalos; want equal):")
for s, r in dc.count_check(tree, cats, SM).items():
    print(f"  file {s}: {r}")
print("\nCONSISTENCY CHECK (tree Mass vs catalogue SubhaloMass; want median_abs_dex ~ 0):")
for s, r in dc.consistency_check(tree, cats, SM).items():
    print(f"  snap {s}: {r}")

b, y, meta, rep = dc.build_tree_batch(tree, cats, a.snaps_in, a.final, np.zeros(1), a.mstar_min, a.ssfr, snap_map=SM)
print("\nBUILD REPORT:", json.dumps(rep, indent=1))
print("shapes:", {k: v.shape for k, v in b.items()}, " y:", y.shape)
lm = meta["logmh_final"]
print("\nquenched fraction by halo-mass bin (z=0 label):")
for lo, hi in [(9, 10), (10, 11), (11, 12), (12, 14)]:
    m = (lm >= lo) & (lm < hi)
    if m.sum():
        print(f"  logMsub [{lo},{hi}): N={m.sum():4d} quenched={y[m].mean():.2f}")
print("\nBREAKDOWN at z=0 by stellar mass (SFR0 = fraction with SFR exactly 0; Q = quenched fraction at sSFR threshold):")
ms, sf, cen = meta["mstar_final"], meta["sfr_final"], meta["central_final"] > 0.5
lms = np.log10(ms)
for name, sel in (("centrals", cen), ("satellites", ~cen)):
    print(f"  {name}:")
    for lo, hi in [(9.0, 9.5), (9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 13.0)]:
        m = sel & (lms >= lo) & (lms < hi)
        if m.sum() == 0:
            continue
        ss = sf[m] / ms[m]
        print(f"    logM* [{lo},{hi}): N={m.sum():4d}  SFR0={np.mean(sf[m] == 0):.2f}  "
              f"Q(<1e-10.5)={np.mean(ss < 10**-10.5):.2f}  Q(<1e-11)={np.mean(ss < 1e-11):.2f}  "
              f"Q(<1e-11.5)={np.mean(ss < 10**-11.5):.2f}")
print(f"  overall SFR==0 fraction: {np.mean(sf == 0):.2f}")
if a.save:
    np.savez_compressed(a.save, y=y, **b, **meta)
    print("saved", a.save)