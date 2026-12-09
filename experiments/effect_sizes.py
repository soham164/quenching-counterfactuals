"""How much does each 1P parameter step move the quenched fraction, relative to the BE noise floor?

  python experiments\\effect_sizes.py --dir processed
Needs processed BE_*.npz (fiducial, >=3 sims) and 1P_1P_pX_step.npz files (from process_sims.py --set 1P).
z = (Q_1P - mean Q_BE) / (sigma_BE * sqrt(1 + 1/n_BE)).   |z| > ~3 is a detectable effect.
"""
import argparse, glob, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from cfq.data_camels import PARAM_NAMES
from _select import q_bin, DM_BINS

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="processed")
ap.add_argument("--dm-min", type=float, default=2e10)
ap.add_argument("--sigma-floor", type=float, default=0.005, help="lower bound on sigma to avoid huge z from tiny scatter")
a = ap.parse_args()
BINS = DM_BINS


def q_of(d, lo, hi):
    return q_bin(d, a.dm_min, lo, hi)[0]


be = [np.load(f) for f in sorted(glob.glob(os.path.join(a.dir, "BE_*.npz")))]
if len(be) < 3:
    sys.exit("need >=3 BE sims processed")
stats = {}
for name, lo, hi in BINS:
    q = np.array([q_of(d, lo, hi) for d in be]); q = q[~np.isnan(q)]
    stats[name] = (q.mean(), max(q.std(ddof=1), a.sigma_floor))
print(f"fiducial from {len(be)} BE sims: " + "  ".join(f"{k}: {v[0]:.3f}±{v[1]:.3f}" for k, v in stats.items()))
rows = []
for f in sorted(glob.glob(os.path.join(a.dir, "1P_*.npz"))):
    m = re.search(r"1P_p(\d+)_(n?\d)", os.path.basename(f))
    if not m:
        if re.search(r"1P_1P_0\.npz$", os.path.basename(f)):
            rows.append((0, "fid", np.load(f)))        # fiducial consistency check: dQ should be ~0
        continue
    pi, step = int(m.group(1)), m.group(2)
    d = np.load(f)
    rows.append((pi, step, d))
rows.sort(key=lambda r: (r[0], r[1]))
print(f"\n{'param':34s} {'step':>4s} {'N(sel)':>6s} " + " ".join(f"{n+' dQ (z)':>16s}" for n, _, _ in BINS))
for pi, step, d in rows:
    nm = PARAM_NAMES[pi - 1] if 1 <= pi <= 28 else ("FIDUCIAL 1P_0 (should be ~0)" if pi == 0 else "?")
    cells = []
    for name, lo, hi in BINS:
        mu, sg = stats[name]
        dq = q_of(d, lo, hi) - mu
        z = dq / (sg * np.sqrt(1 + 1 / len(be)))
        cells.append(f"{dq:+.3f} ({z:+.1f})")
    print(f"p{pi:<2d} {nm:30s} {step:>4s} {q_bin(d, a.dm_min)[1]:6d} " + " ".join(f"{c:>16s}" for c in cells))