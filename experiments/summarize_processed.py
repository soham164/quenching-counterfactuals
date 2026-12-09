"""One line per processed simulation: how many galaxies pass the DM-mass selection, and their quenched fraction.

  python experiments\\summarize_processed.py --dir C:\\Users\\soham\\pp2\\processed --pattern "LH_*.npz" --dm-min 6.3e10
"""
import argparse, glob, os, warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="processed")
ap.add_argument("--pattern", default="*.npz")
ap.add_argument("--dm-min", type=float, default=6.3e10)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, a.pattern)), key=lambda f: [int(x) if x.isdigit() else x for x in __import__("re").split(r"(\d+)", os.path.basename(f))])
print(f"{'file':26s} {'N all':>7s} {'N sel':>6s} {'Q sel':>6s} {'Q DM10.8-11.3':>14s} {'Q DM11.3+':>10s} {'MB':>6s}")
ns, qs = [], []
for f in files:
    d = np.load(f)
    if "mdm_cut" not in d.files:
        print(f"{os.path.basename(f):26s} (old format, no mdm_cut)"); continue
    m = d["mdm_cut"] >= a.dm_min
    lm = np.log10(np.maximum(d["mdm_cut"], 1.0))
    b1, b2 = m & (lm < 11.3), m & (lm >= 11.3)
    q = lambda mm: d["y"][mm].mean() if mm.sum() >= 5 else float("nan")
    print(f"{os.path.basename(f):26s} {len(d['y']):7d} {m.sum():6d} {q(m):6.3f} {q(b1):14.3f} {q(b2):10.3f} {os.path.getsize(f)/1e6:6.1f}")
    ns.append(m.sum()); qs.append(q(m))
if ns:
    print(f"\n{len(ns)} sims: N sel mean {np.mean(ns):.0f} (min {np.min(ns)}, max {np.max(ns)});  Q sel mean {np.nanmean(qs):.3f} (min {np.nanmin(qs):.3f}, max {np.nanmax(qs):.3f})")