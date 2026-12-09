"""Chaos noise floor from the BE set (same ICs, same parameters, different chaos).

  python experiments\\noise_floor.py --dir processed --pattern "BE_*.npz"

The BE sims contain the SAME galaxies, so the sim-to-sim standard deviation of a bin's quenched fraction IS the noise
floor (no binomial correction applies).  Comparing one varied sim with the fiducial adds the two variances, so
a shift smaller than ~2.5*sqrt(2)*sigma is not detectable.  sigma itself is uncertain by ~ 1/sqrt(2(n-1)).
"""
import argparse, glob, os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _select import q_bin, DM_BINS

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="processed")
ap.add_argument("--pattern", default="BE_*.npz")
ap.add_argument("--dm-min", type=float, default=2e10, help="select z=0 galaxies whose main progenitor has DM mass >= this at the cut (Msun)")
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, a.pattern)))
print(f"{len(files)} simulations")
if len(files) < 2:
    raise SystemExit("need >=2 simulations to measure scatter")
D = [np.load(f) for f in files]
bins = DM_BINS
rel = 1 / np.sqrt(2 * (len(D) - 1))
print(f"(sigma uncertain by ~{100*rel:.0f}% with {len(D)} sims)")
print(f"{'bin':14s} {'N/sim':>6s} {'mean Q':>7s} {'sigma (noise floor)':>20s} {'min detectable shift*':>22s}")
for sel_name, sel in (("all galaxies", None), ("centrals", True), ("satellites", False)):
    print(f"-- {sel_name}")
    for name, lo, hi in bins:
        q, n = [], []
        for d in D:
            qq, nn = q_bin(d, a.dm_min, lo, hi, sel)
            if not np.isnan(qq):
                q.append(qq); n.append(nn)
        if len(q) < 2:
            continue
        q, n = np.array(q), np.array(n)
        sig = q.std(ddof=1)
        print(f"{name:14s} {n.mean():6.0f} {q.mean():7.3f} {sig:20.3f} {2.5*np.sqrt(2)*sig:22.3f}")
print("* 2.5 sigma of the difference between one varied sim and one fiducial sim")