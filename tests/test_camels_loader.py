"""Tests the CAMELS loader on a MOCK dataset with the real field names (no CAMELS files needed)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import h5py
import pytest
from cfq import data_camels as dc

H = 0.6711
SAVED = [54, 56, 58, 60, 62, 64]
SNAPS_IN, FINAL = [56, 58, 60, 62], 64


def make_mock(tmp, n_gal=200, seed=0, n_gap=5, tree_numbering=False):
    rng = np.random.default_rng(seed)
    nodes = []       # dict per node
    exp = {}         # final node key -> expectations
    ids = iter(rng.permutation(10**6)[: 10**5] + 1)

    def new_node(snap, ms=None):
        ms = 10 ** rng.uniform(8.5, 11.5) if ms is None else ms
        n = dict(id=next(ids), snap=snap, mstar=ms, mgas=ms * 10 ** rng.uniform(-1, 0.5),
                 sfr=ms * 10 ** rng.uniform(-12, -9.5), mbh=ms * 1e-3, msub=ms * 10 ** rng.uniform(1.2, 2.2),
                 fp=-1, nx=-1, desc=-1, secs=[])
        nodes.append(n)
        return n

    finals = []
    gap_set = set(range(n_gap))
    for g in range(n_gal):
        chain = {}
        for s in reversed(SAVED):
            chain[s] = new_node(s, ms=10 ** rng.uniform(9.2, 11.5) if s == FINAL else None)
        for i in range(len(SAVED) - 1, 0, -1):
            s, sp = SAVED[i], SAVED[i - 1]
            chain[s]["fp"] = chain[sp]["id"]
            chain[sp]["desc"] = chain[s]["id"]
            prev = chain[sp]
            nsec = rng.integers(0, 4)
            for _ in range(nsec):
                sec = new_node(sp)
                sec["desc"] = chain[s]["id"]
                prev["nx"] = sec["id"] if prev["nx"] == -1 else prev["nx"]
                chain[s]["secs"].append(sec)
            # link sibling chain: prev -> sec1 -> sec2 ...
            last = prev
            for sec in chain[s]["secs"]:
                last["nx"] = sec["id"]
                last = sec
        if g in gap_set:   # broken chain: final's progenitor skips snapshot 60 -> must be dropped
            chain[62]["fp"] = chain[58]["id"]
        finals.append(chain)

    # catalogue index assignment per snapshot (shuffled, with decoys)
    cat_idx, cat_size = {}, {}
    for s in SAVED:
        ns = [n for n in nodes if n["snap"] == s]
        size = len(ns) + 25
        perm = rng.permutation(size)
        for n, p in zip(ns, perm):
            n["sub"] = int(p)
        cat_size[s] = size
    # tree array (rows shuffled)
    dt = np.dtype([("SubhaloID", "<i8"), ("FirstProgenitorID", "<i8"), ("NextProgenitorID", "<i8"),
                   ("DescendantID", "<i8"), ("SnapNum", "<i8"), ("SubfindID", "<i4"), ("Mass", "<f4")])
    rows = rng.permutation(len(nodes))
    tr = np.zeros(len(nodes), dt)
    for r, k in enumerate(rows):
        n = nodes[k]
        tr[r] = (n["id"], n["fp"], n["nx"], n["desc"], SAVED.index(n["snap"]) if tree_numbering else n["snap"], n["sub"], n["msub"] * H / 1e10)
    with h5py.File(f"{tmp}/tree.hdf5", "w") as f:
        f["Tree"] = tr
    # catalogues
    for s in SAVED:
        size = cat_size[s]
        a = {k: np.zeros(size) + (1.0 if k == "msub" else 0) for k in ["mstar", "mgas", "sfr", "mbh", "msub"]}
        for n in nodes:
            if n["snap"] == s:
                for k in a:
                    a[k][n["sub"]] = n[k]
        # decoys: arbitrary small galaxies
        with h5py.File(f"{tmp}/groups_{s:03d}.hdf5", "w") as f:
            f.create_group("Header")
            f["Header"].attrs.update(dict(HubbleParam=H, Time=1 / (1 + 0.1 * (64 - s)) , Redshift=0.1 * (64 - s),
                                           BoxSize=25000.0, Omega0=0.3, OmegaLambda=0.7))
            mt = np.zeros((size, 6)); mt[:, 0] = a["mgas"] * H / 1e10; mt[:, 1] = a["msub"] * 0.85 * H / 1e10; mt[:, 4] = a["mstar"] * H / 1e10
            f["Subhalo/SubhaloMassType"] = mt
            f["Subhalo/SubhaloMass"] = a["msub"] * H / 1e10
            f["Subhalo/SubhaloSFR"] = a["sfr"]
            f["Subhalo/SubhaloBHMass"] = a["mbh"] * H / 1e10
            f["Subhalo/SubhaloGasMetallicity"] = np.full(size, 0.01)
            f["Subhalo/SubhaloGrNr"] = np.arange(size, dtype=np.int32)
            f["Subhalo/SubhaloPos"] = rng.uniform(0, 25000, (size, 3))
            f["Subhalo/SubhaloVel"] = rng.normal(0, 100, (size, 3))
            f["Group/GroupFirstSub"] = np.arange(size, dtype=np.int32)
            f["Group/Group_M_Crit200"] = np.ones(size, np.float32)
    for g, ch in enumerate(finals):
        exp[ch[FINAL]["sub"]] = dict(chain=ch, gap=(g in gap_set))
    return exp


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("mock"))
    exp = make_mock(d)
    tree = dc.read_tree(f"{d}/tree.hdf5")
    cats = {s: dc.read_catalog(f"{d}/groups_{s:03d}.hdf5") for s in SAVED}
    return d, exp, tree, cats


def _build(tree, cats, **kw):
    return dc.build_tree_batch(tree, cats, SNAPS_IN, FINAL, np.array([.1, .2, .3]), mstar_min=1e9, **kw)


def test_shapes_and_drops(mock):
    d, exp, tree, cats = mock
    b, y, meta, rep = _build(tree, cats)
    dc.validate_batch(b, tin=len(SNAPS_IN))
    n_massive = sum(1 for k, v in exp.items() if v["chain"][FINAL]["mstar"] >= 1e9)
    n_gap_massive = sum(1 for k, v in exp.items() if v["gap"] and v["chain"][FINAL]["mstar"] >= 1e9)
    assert rep["n_final_massive"] == n_massive
    assert len(y) == n_massive - n_gap_massive          # broken-chain galaxies must be dropped
    assert rep["n_dropped_broken_chain"] == n_gap_massive


def test_spine_alignment_via_shuffled_indices(mock):
    d, exp, tree, cats = mock
    b, y, meta, rep = _build(tree, cats)
    for i, fs in enumerate(meta["final_subfind"]):
        ch = exp[fs]["chain"]
        for j, s in enumerate(SNAPS_IN):
            assert np.isclose(b["main_x"][i, j, dc.LMS], np.log10(ch[s]["mstar"] + 1), atol=1e-4)
            assert np.isclose(b["main_x"][i, j, dc.LMBH], np.log10(ch[s]["mbh"] + 1), atol=1e-4)


def test_side_branches_top_by_mass_and_ratio(mock):
    d, exp, tree, cats = mock
    b, y, meta, rep = _build(tree, cats)
    checked = 0
    for i, fs in enumerate(meta["final_subfind"]):
        ch = exp[fs]["chain"]
        for j in range(1, len(SNAPS_IN)):
            s, sp = SNAPS_IN[j], SNAPS_IN[j - 1]
            secs = sorted(ch[s]["secs"], key=lambda n: -n["msub"])[:dc.S]
            got = int(b["sec_m"][i, j - 1].sum())
            assert got == len(secs)
            for q, sec in enumerate(secs):
                ratio = np.log10(sec["msub"] / ch[sp]["msub"])
                assert np.isclose(b["sec_e"][i, j - 1, q, 0], ratio, atol=2e-3)
                assert np.isclose(b["sec_x"][i, j - 1, q, dc.LMS], np.log10(sec["mstar"] + 1), atol=1e-4)
                checked += 1
    assert checked > 50


def test_no_leakage_from_final_snapshot(mock):
    d, exp, tree, cats = mock
    b1, y1, m1, _ = _build(tree, cats)
    cats2 = dict(cats)
    c = dict(cats[FINAL]); c["sfr"] = c["sfr"] * 0 + 1e3          # change ONLY the z=0 SFR
    cats2[FINAL] = c
    b2, y2, m2, _ = _build(tree, cats2)
    for k in b1:
        assert np.array_equal(b1[k], b2[k]), f"input {k} changed when only the z=0 label data changed"
    assert not np.array_equal(y1, y2)


def test_consistency_check_passes_on_aligned_data(mock):
    d, exp, tree, cats = mock
    res = dc.consistency_check(tree, {s: cats[s] for s in SAVED})
    for s, r in res.items():
        assert r["median_abs_dex"] < 1e-3 and r["n_out_of_range"] == 0


def test_consistency_check_detects_misaligned_indices(mock):
    d, exp, tree, cats = mock
    bad = dict(cats[60]); perm = np.random.default_rng(1).permutation(len(bad["msub"]))
    bad["msub"] = bad["msub"][perm]
    res = dc.consistency_check(tree, {60: bad})
    assert res[60]["median_abs_dex"] > 0.05


def test_read_params(tmp_path):
    p = tmp_path / "p.txt"
    p.write_text("# name p1 p2 seed\n1P_0 0.3 0.8 5\n1P_p1_n1 0.2 0.8 5\n")
    d = dc.read_params(str(p))
    assert np.allclose(d["1P_0"], [0.3, 0.8]) and "1P_p1_n1" in d


def test_snapshot_number_mapping_file_vs_tree(tmp_path):
    """Real CAMELS: tree SnapNum is 0..N-1 while catalogue files use another numbering."""
    d1, d2 = str(tmp_path / "a"), str(tmp_path / "b")
    os.makedirs(d1); os.makedirs(d2)
    make_mock(d1, seed=3); make_mock(d2, seed=3, tree_numbering=True)
    smap = {s: i for i, s in enumerate(SAVED)}
    out = []
    for d, sm in ((d1, None), (d2, smap)):
        tree = dc.read_tree(f"{d}/tree.hdf5")
        cats = {s: dc.read_catalog(f"{d}/groups_{s:03d}.hdf5") for s in SAVED}
        out.append(dc.build_tree_batch(tree, cats, SNAPS_IN, FINAL, np.zeros(3), 1e9, snap_map=sm))
        cc = dc.count_check(tree, cats, sm)
        assert all(v["tree_rows"] > 0 for v in cc.values())
        assert all(r["median_abs_dex"] < 1e-3 for r in dc.consistency_check(tree, cats, sm).values())
    for k in out[0][0]:
        assert np.array_equal(out[0][0][k], out[1][0][k])
    assert np.array_equal(out[0][1], out[1][1])


def test_wrong_mapping_is_detected(tmp_path):
    d = str(tmp_path); make_mock(d, seed=4, tree_numbering=True)
    tree = dc.read_tree(f"{d}/tree.hdf5")
    cats = {s: dc.read_catalog(f"{d}/groups_{s:03d}.hdf5") for s in SAVED}
    wrong = {s: min(i + 1, 5) for i, s in enumerate(SAVED)}
    res = dc.consistency_check(tree, cats, wrong)
    assert any(r["median_abs_dex"] > 0.05 for r in res.values())


def test_normalise_theta_log_and_lin():
    lo = np.array([0.1, 0.6] + [1.0] * 26); hi = np.array([0.5, 1.0] + [100.0] * 26)
    allr = np.vstack([lo, hi])
    fid = np.array([0.3, 0.8] + [10.0] * 26)          # geometric mid for log params, arithmetic mid for lin
    th = dc.normalise_theta(fid, allr)[0]
    assert np.isclose(th[0], 0.5) and np.isclose(th[1], 0.5)
    assert np.isclose(th[2], 0.5)                     # p3 is log: 10 is the geometric mid of 1..100
    assert th.min() >= 0 and th.max() <= 1


def test_param_table_has_28_named_entries():
    assert len(dc.PARAM_NAMES) == 28 and dc.PARAM_NAMES[2] == "WindEnergyIn1e51erg" and dc.PARAM_NAMES[24] == "BlackHoleFeedbackFactor"
    assert dc.PARAM_NAMES[3] == "RadioFeedbackFactor" and dc.PARAM_NAMES[4] == "VariableWindVelFactor"   # verified on the real 1P header


def test_superset_keeps_all_and_label_floor_matches_old_label(mock):
    d, exp, tree, cats = mock
    b_old, y_old, m_old, _ = dc.build_tree_batch(tree, cats, SNAPS_IN, FINAL, np.zeros(3), mstar_min=1e9)
    b_all, y_all, m_all, rep = dc.build_tree_batch(tree, cats, SNAPS_IN, FINAL, np.zeros(3), mstar_min=0.0)
    assert len(y_all) >= len(y_old)
    old_ids = set(m_old["final_subfind"].tolist())
    sel = np.array([i in old_ids for i in m_all["final_subfind"].tolist()])
    order_old = np.argsort(m_old["final_subfind"]); order_new = np.argsort(m_all["final_subfind"][sel])
    assert np.array_equal(y_old[order_old], y_all[sel][order_new])        # same label where M* >= floor
    assert np.all(np.isfinite(m_all["mdm_cut"])) and (m_all["mdm_cut"] > 0).all()
    assert np.isfinite(b_all["main_x"]).all()


def test_dm_selection_is_unaffected_by_final_stellar_mass(mock):
    """Selecting on DM mass at the cut must not change when only z=0 baryon data change."""
    d, exp, tree, cats = mock
    _, _, m1, _ = dc.build_tree_batch(tree, cats, SNAPS_IN, FINAL, np.zeros(3), mstar_min=0.0)
    c2 = dict(cats); c = dict(cats[FINAL]); c["mstar"] = c["mstar"] * 0.01; c["sfr"] = c["sfr"] * 5
    c2[FINAL] = c
    _, _, m2, _ = dc.build_tree_batch(tree, c2, SNAPS_IN, FINAL, np.zeros(3), mstar_min=0.0)
    assert np.array_equal(m1["final_subfind"], m2["final_subfind"])
    assert np.array_equal(m1["mdm_cut"], m2["mdm_cut"])