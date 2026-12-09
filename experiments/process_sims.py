"""Process downloaded CAMELS simulations into small .npz files (and optionally delete the raw files).

Expected raw layout:   ROOT/<SET>/<SIM>/tree.hdf5  and  ROOT/<SET>/<SIM>/groups_056.hdf5 ... groups_090.hdf5
Example:
  python experiments\\process_sims.py --root C:\\Users\\soham\\Documents\\camels_data --set BE --sims BE_0 BE_1
"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfq.pipeline import process_sim

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--set", required=True, help="e.g. BE, 1P, CV, LH, SB28")
ap.add_argument("--sims", nargs="+", required=True)
ap.add_argument("--out", default="processed")
ap.add_argument("--snaps-in", type=int, nargs="+", default=[56, 58, 60, 62, 64, 66, 68, 70, 72])
ap.add_argument("--final", type=int, default=90)
ap.add_argument("--mstar-min", type=float, default=0.0, help="0 = keep ALL z=0 subhalos with a valid history (selection is done later, on dark-matter mass)")
ap.add_argument("--label-floor", type=float, default=1e9)
ap.add_argument("--ssfr", type=float, default=1e-11)
ap.add_argument("--max-count-mismatch", type=float, default=0.05, help="skip a sim if tree rows and catalogue counts differ by more than this fraction")
ap.add_argument("--identity", action="store_true", help="mock data: tree and file snapshot numbers identical")
ap.add_argument("--delete-raw", action="store_true", help="delete tree.hdf5/groups_*.hdf5 after a successful save")
a = ap.parse_args()
for sim in a.sims:
    process_sim(a.root, a.set, sim, a.out, a.snaps_in, a.final, a.mstar_min, a.ssfr, a.label_floor,
                a.identity, a.max_count_mismatch, a.delete_raw)