"""CAMELS parameter files -> normalised 6-d theta = [Omega_m, sigma_8, A_SN1, A_AGN1, A_SN2, A_AGN2].

Slot order == p1..p6 of the 1P file header (VERIFIED on the real file): p3=A_SN1 (WindEnergyIn1e51erg),
p4=A_AGN1 (RadioFeedbackFactor), p5=A_SN2 (VariableWindVelFactor), p6=A_AGN2 (RadioFeedbackReorientation).  The LH file may order its columns differently, so columns are
matched BY NAME from the header (or an explicit list).  All six are normalised to [0,1] over the prior range
(log for the four feedback parameters), which also removes unit differences between LH (dimensionless factors) and
the 28-parameter files (physical values): fiducial -> 0.5 for every slot.
"""
from __future__ import annotations
import re
import numpy as np

SLOTS = ["Omega_m", "sigma_8", "A_SN1", "A_AGN1", "A_SN2", "A_AGN2"]
SLOT_SCALE = ["lin", "lin", "log", "log", "log", "log"]
# prior ranges of the 28-parameter file for p1..p6 (Ni et al. 2023); used to normalise the 1P rows
PRIOR_1P = [(0.1, 0.5), (0.6, 1.0), (0.9, 14.4), (0.25, 4.0), (3.7, 14.8), (10.0, 40.0)]
_PAT = {"Omega_m": r"omega.?(m|0)?$", "sigma_8": r"sigma.?8", "A_SN1": r"a.?sn.?1", "A_SN2": r"a.?sn.?2",
        "A_AGN1": r"a.?agn.?1", "A_AGN2": r"a.?agn.?2"}


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read_param_table(path: str, prefix: str | None = None):
    """Return (header_names or None, {sim_name: np.array(all numeric columns)}).
    Handles 'sim_name v1 v2 ... seed' rows and purely numeric rows (then sim name = f'{prefix}_{row_index}')."""
    header, rows, k = None, {}, 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        tok = line.lstrip("#").split()
        nums = []
        for t in tok:
            try:
                nums.append(float(t))
            except ValueError:
                nums.append(None)
        if line.startswith("#") or (nums.count(None) >= max(2, len(tok) // 2)):
            header = tok
            continue
        if nums[0] is None:                       # first token is the simulation name
            rows[tok[0]] = np.array([float(x) for x in tok[1:]])
        else:                                     # numeric-only rows
            assert prefix, "numeric-only parameter file: pass the set prefix"
            rows[f"{prefix}_{k}"] = np.array(nums)
        k += 1
    return header, rows


def match_columns(header, ncols, explicit=None):
    """Map each slot to a column index. header may include a leading 'name' token and a trailing 'seed'."""
    names = list(explicit) if explicit else (list(header) if header else None)
    if names is None:
        raise ValueError("parameter file has no header: pass --lh-columns Omega_m,sigma_8,A_SN1,A_AGN1,A_SN2,A_AGN2 (file order)")
    names = [n for n in names]
    if len(names) == ncols + 1:                   # leading sim-name token
        names = names[1:]
    if len(names) != ncols:
        raise ValueError(f"header has {len(names)} names but rows have {ncols} numeric columns: {names}")
    idx = []
    for slot in SLOTS:
        hit = [i for i, n in enumerate(names) if re.search(_PAT[slot], _norm(n))]
        if len(hit) != 1:
            raise ValueError(f"could not uniquely match {slot} in header {names}")
        idx.append(hit[0])
    return idx, names


def theta_from_table(rows: dict, idx, ranges=None):
    """Normalise to [0,1]. ranges=None: use per-column min/max over all rows of the file (LH: ~ prior bounds)."""
    M = np.array([rows[k][idx] for k in rows])
    out = {}
    lo = M.min(0) if ranges is None else np.array([r[0] for r in ranges])
    hi = M.max(0) if ranges is None else np.array([r[1] for r in ranges])
    for k, r in rows.items():
        v = r[idx]
        t = np.zeros(6)
        for j, sc in enumerate(SLOT_SCALE):
            f = np.log10 if sc == "log" else (lambda x: x)
            t[j] = (f(v[j]) - f(lo[j])) / (f(hi[j]) - f(lo[j]))
        out[k] = np.clip(t, 0, 1)
    return out, lo, hi


EXPECTED_1P_HEADER = ["omega0", "sigma8", "windenergyin1e51erg", "radiofeedbackfactor", "variablewindvelfactor",
                      "radiofeedbackre"]   # prefix of "RadioFeedbackReiorientationFactor" (typo in the file)


def verify_1p_header(header) -> bool:
    """True if the first six columns of the 1P file header are the expected parameters in the expected order."""
    if not header:
        return False
    names = [_norm(h) for h in header]
    if names and names[0] in ("name", "simulation", "sim"):
        names = names[1:]
    return all(names[i].startswith(EXPECTED_1P_HEADER[i]) for i in range(6)) if len(names) >= 6 else False