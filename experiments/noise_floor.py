"""Chaos noise floor from the BE set (same ICs, same parameters, different chaos).

  python experiments\\noise_floor.py --dir processed --pattern "BE_*.npz"

The BE sims contain the SAME galaxies, so the sim-to-sim standard deviation of a bin's quenched fraction IS the noise
floor (no binomial correction applies).  Comparing one varied sim with the fiducial adds the two variances, so
a shift smaller than ~2.5*sqrt(2)*sigma is not detectable.  sigma itself is uncertain by ~ 1/sqrt(2(n-1)).
"""
import argparse, glob, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="processed")
ap.add_argument("--pattern", default="BE_*.npz")
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.dir, a.pattern)))
print(f"{len(files)} simulations")
if len(files) < 2:
    raise SystemExit("need >=2 simulations to measure scatter")
D = [np.load(f) for f in files]
bins = [("all", None, None), ("M* 9-10", 9.0, 10.0), ("M* 10-10.5", 10.0, 10.5), ("M* 10.5-12", 10.5, 12.0)]
rel = 1 / np.sqrt(2 * (len(D) - 1))
print(f"(sigma uncertain by ~{100*rel:.0f}% with {len(D)} sims)")
print(f"{'bin':14s} {'N/sim':>6s} {'mean Q':>7s} {'sigma (noise floor)':>20s} {'min detectable shift*':>22s}")
for sel_name, sel in (("all galaxies", None), ("centrals", True), ("satellites", False)):
    print(f"-- {sel_name}")
    for name, lo, hi in bins:
        q, n = [], []
        for d in D:
            m = np.ones(len(d["y"]), bool)
            if lo is not None:
                lm = np.log10(d["mstar_final"])
                m &= (lm >= lo) & (lm < hi)
            if sel is not None:
                m &= (d["central_final"] > 0.5) == sel
            if m.sum() >= 5:
                q.append(d["y"][m].mean()); n.append(m.sum())
        if len(q) < 2:
            continue
        q, n = np.array(q), np.array(n)
        sig = q.std(ddof=1)
        print(f"{name:14s} {n.mean():6.0f} {q.mean():7.3f} {sig:20.3f} {2.5*np.sqrt(2)*sig:22.3f}")
print("* 2.5 sigma of the difference between one varied sim and one fiducial sim")