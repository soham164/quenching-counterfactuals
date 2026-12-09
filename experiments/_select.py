"""Shared galaxy selection for the analysis scripts: by dark-matter mass at the cut redshift (barely changed by
feedback), NOT by stellar mass (strongly changed by feedback => selection on a post-treatment variable)."""
import numpy as np

DM_BINS = [("all", None, None), ("DM 10.3-10.8", 10.3, 10.8), ("DM 10.8-11.3", 10.8, 11.3), ("DM 11.3+", 11.3, 15.0)]


def load_sel(d, dm_min):
    if "mdm_cut" not in d.files:
        raise SystemExit("this .npz predates the DM-selection fix: re-run process_sims.py on freshly downloaded files")
    return d["mdm_cut"] >= dm_min


def q_bin(d, dm_min, lo=None, hi=None, central=None):
    m = load_sel(d, dm_min)
    if lo is not None:
        lm = np.log10(np.maximum(d["mdm_cut"], 1.0))
        m &= (lm >= lo) & (lm < hi)
    if central is not None:
        m &= (d["central_cut"] > 0.5) == central
    return (d["y"][m].mean() if m.sum() >= 5 else np.nan), int(m.sum())