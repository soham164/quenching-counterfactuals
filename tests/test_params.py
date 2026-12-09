import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
from cfq import params as pr


def _w(tmp_path, text):
    p = tmp_path / "p.txt"; p.write_text(text); return str(p)


def test_header_with_names_and_column_matching(tmp_path):
    f = _w(tmp_path, "# name Omega_m sigma_8 A_SN1 A_AGN1 A_SN2 A_AGN2 seed\nLH_0 0.3 0.8 1.0 1.0 1.0 1.0 7\nLH_1 0.1 0.6 4.0 0.25 2.0 0.5 8\nLH_2 0.5 1.0 0.25 4.0 0.5 2.0 9\n")
    h, rows = pr.read_param_table(f)
    idx, names = pr.match_columns(h, len(rows["LH_0"]))
    assert idx == [0, 1, 2, 3, 4, 5]                      # slot order == file order (Omega, sigma8, SN1, AGN1, SN2, AGN2)
    th, lo, hi = pr.theta_from_table(rows, idx)
    assert th["LH_1"][2] == pytest.approx(1.0) and th["LH_2"][2] == pytest.approx(0.0)    # A_SN1 4.0 -> 1, 0.25 -> 0 (log)


def test_log_scaling_midpoint_is_half(tmp_path):
    f = _w(tmp_path, "# name Omega_m sigma_8 A_SN1 A_AGN1 A_SN2 A_AGN2 seed\nA 0.1 0.6 0.25 0.25 0.5 0.5 1\nB 0.5 1.0 4.0 4.0 2.0 2.0 1\nC 0.3 0.8 1.0 1.0 1.0 1.0 1\n")
    h, rows = pr.read_param_table(f)
    idx, _ = pr.match_columns(h, 6 + 1)
    th, _, _ = pr.theta_from_table(rows, idx)
    assert np.allclose(th["C"], 0.5)                        # fiducial = geometric/arithmetic midpoint


def test_numeric_only_rows_use_prefix_and_need_explicit_columns(tmp_path):
    f = _w(tmp_path, "0.3 0.8 1.0 1.0 1.0 1.0 7\n0.2 0.7 2.0 0.5 1.0 1.0 8\n")
    h, rows = pr.read_param_table(f, prefix="LH")
    assert set(rows) == {"LH_0", "LH_1"} and h is None
    with pytest.raises(ValueError):
        pr.match_columns(h, 7)
    idx, _ = pr.match_columns(h, 7, explicit="Omega_m,sigma_8,A_SN1,A_SN2,A_AGN1,A_AGN2,seed".split(","))
    assert idx == [0, 1, 2, 4, 3, 5]                      # explicit file order SN1,SN2,AGN1,AGN2 -> slots SN1,AGN1,SN2,AGN2


def test_ambiguous_header_fails_loudly(tmp_path):
    with pytest.raises(ValueError):
        pr.match_columns(["name", "a", "b", "c", "d", "e", "f", "seed"], 7)


def test_1p_rows_normalise_with_prior_ranges(tmp_path):
    f = _w(tmp_path, "# name p1 p2 p3 p4 p5 p6 seed\n1P_0 0.3 0.8 3.6 1.0 7.4 20.0 5\n1P_p3_2 0.3 0.8 14.4 1.0 7.4 20.0 5\n")
    h, rows = pr.read_param_table(f)
    th, _, _ = pr.theta_from_table(rows, list(range(6)), ranges=pr.PRIOR_1P)
    assert np.allclose(th["1P_0"], 0.5, atol=1e-6) and th["1P_p3_2"][2] == pytest.approx(1.0)


def test_real_1p_header_verifies_and_swapped_one_does_not():
    real = ("#Name Omega0 sigma8 WindEnergyIn1e51erg RadioFeedbackFactor VariableWindVelFactor "
            "RadioFeedbackReiorientationFactor OmegaBaryon HubbleParam").split()
    assert pr.verify_1p_header(real)
    swapped = ["#Name", "Omega0", "sigma8", "WindEnergyIn1e51erg", "VariableWindVelFactor", "RadioFeedbackFactor",
               "RadioFeedbackReiorientationFactor"]
    assert not pr.verify_1p_header(swapped) and not pr.verify_1p_header(None)


def test_real_lh_header_parses(tmp_path):
    f = _w(tmp_path, "#Name  Omega_m sigma_8 A_SN1   A_AGN1  A_SN2   A_AGN2  seed\n  LH_0 0.30900 0.97900 3.11234 1.12194 0.66850 0.53182 0\n  LH_1 0.30260 0.93940 3.42001 3.96137 1.03311 1.16070 1\n")
    h, rows = pr.read_param_table(f)
    idx, names = pr.match_columns(h, 7)
    assert idx == [0, 1, 2, 3, 4, 5] and set(rows) == {"LH_0", "LH_1"}


def test_1p_fiducial_row_name_p1_0_normalises_to_half(tmp_path):
    f = _w(tmp_path, "#Name Omega0 sigma8 WindEnergyIn1e51erg RadioFeedbackFactor VariableWindVelFactor RadioFeedbackReiorientationFactor seed\n1P_p1_0 0.3 0.8 3.6 1 7.4 20 67\n1P_p4_2 0.3 0.8 3.6 4 7.4 20 67\n")
    h, rows = pr.read_param_table(f)
    th, _, _ = pr.theta_from_table(rows, list(range(6)), ranges=pr.PRIOR_1P)
    assert np.allclose(th["1P_p1_0"], 0.5, atol=1e-6)
    assert th["1P_p4_2"][3] == pytest.approx(1.0)          # p4 = A_AGN1 = RadioFeedbackFactor: 4 is the top of its range