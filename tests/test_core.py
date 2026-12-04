import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cfq import synthetic as sy, evaluation as ev
from cfq.model import Config, fit


def test_no_leakage_inputs_stop_at_cut():
    d, y, b, m = sy.run_boxes(2, 50, 0)
    assert d["main_x"].shape[1] == sy.TC + 1          # nothing after TC
    assert d["sec_x"].shape[1] == sy.TC


def test_paired_sims_share_ics_and_differ_in_theta():
    rng = np.random.default_rng(0)
    ics, nz = sy.make_ics(500, rng), sy.make_noise(500, rng)
    t0 = np.full((500, 3), .5); t1 = t0.copy(); t1[:, 1] = .95
    a, b = sy.simulate(ics, nz, t0, t0), sy.simulate(ics, nz, t0, t1)
    # identical pre-cut history when only post-cut theta changes (this is what 'direct' truth relies on)
    assert np.allclose(a["obs"][:, :sy.TC + 1], b["obs"][:, :sy.TC + 1])
    assert (a["y"] != b["y"]).any()


def test_direct_truth_zero_when_theta_unchanged():
    rng = np.random.default_rng(1)
    ics, nz = sy.make_ics(200, rng), sy.make_noise(200, rng)
    t0 = np.full((200, 3), .5)
    p0, p1 = ev.mc_truth(ics, t0, t0, "direct", nz, 8, 0)
    assert np.allclose(p0, p1) and ev.mc_truth(ics, t0, t0, "total", None, 8, 0)[0].shape == (200,)


def test_agn_dominates_massive_in_truth():
    rng = np.random.default_rng(2)
    ics, nz = sy.make_ics(3000, rng), sy.make_noise(3000, rng)
    t0 = np.full((3000, 3), .5); t1 = t0.copy(); t1[:, 1] = .9
    a, b = sy.simulate(ics, nz, t0, t0)["y"], sy.simulate(ics, nz, t1, t1)["y"]
    mass = ics.logmh[:, -1] > 12.2
    assert (b - a)[mass].mean() > (b - a)[~mass].mean()


def test_model_learns_and_is_deterministic():
    tr, ytr, _, _ = sy.run_boxes(12, 150, 0); va, yva, _, _ = sy.run_boxes(3, 150, 1)
    m = fit(tr, ytr, va, yva, Config(epochs=4), seed=0)
    p = m.proba(va)
    assert ev.clf_metrics(p, yva)["auc"] > 0.7 and np.allclose(p, m.proba(va))


def test_ece_perfect():
    y = (np.random.default_rng(0).random(20000) < .3).astype(float)
    assert ev.ece(np.full(20000, .3), y) < 0.02
