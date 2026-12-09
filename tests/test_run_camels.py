import sys, os, subprocess, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_mock_pilot


def test_run_camels_end_to_end_on_mock(tmp_path):
    d = make_mock_pilot.make(str(tmp_path))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = str(tmp_path / "out.json")
    r = subprocess.run([sys.executable, "experiments/run_camels.py", "--dir", d, "--lh-params", f"{d}/LH.txt", "--p1-params", f"{d}/1P.txt",
                        "--dm-min", "1e10", "--members", "2", "--epochs", "6", "--out", out], capture_output=True, text=True, cwd=root)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "baseline: 1P fiducial" in r.stdout
    R = json.load(open(out))
    rows = R["validation_vs_1P"]
    assert len(rows) > 0 and all(not row["sim"].endswith("_0") for row in rows)           # fiducial copies never treated as steps
    assert {row["sim"] for row in rows} == {"1P_p3_n2", "1P_p3_2", "1P_p4_n2", "1P_p4_2"}
    summ = R["validation_summary"]["all six parameters"]["graph_TE"]
    assert summ["n_independent_sims"] == 4
    for k in ("graph_halo_no_mergers", "gbt_halo", "mlp_halo"):
        assert k in R["factual_test"]