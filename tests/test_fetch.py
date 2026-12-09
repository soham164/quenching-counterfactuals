import sys, os, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import fetch_and_process as fp
import test_camels_loader as tl


class LocalCopy:
    """Fake Globus: copies from a 'remote' folder tree (same layout as CAMELS) into the local root."""
    def __init__(self, remote, local_root, fail=()):
        self.remote, self.local_root, self.fail, self.calls = remote, local_root, set(fail), []

    def submit(self, src_path, dst_rel, label):
        self.calls.append((src_path, dst_rel))
        if any(f in src_path for f in self.fail):
            return True                                   # accepted but never arrives (simulates a stuck transfer)
        s = os.path.join(self.remote, src_path.lstrip("/"))
        d = os.path.join(self.local_root, dst_rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        shutil.copy(s, d)
        return True

    def listing(self, path):
        p = os.path.join(self.remote, path.lstrip("/"))
        return os.listdir(p) if os.path.isdir(p) else None


def build_remote(tmp, sims):
    remote = os.path.join(tmp, "remote")
    for i, sim in enumerate(sims):
        scratch = os.path.join(tmp, "scratch_" + sim); os.makedirs(scratch)
        tl.make_mock(scratch, seed=40 + i, n_gal=200)
        fof = os.path.join(remote, "FOF_Subfind/IllustrisTNG/L25n256/LH", sim); tr = os.path.join(remote, "SubLink/IllustrisTNG/L25n256/LH", sim)
        os.makedirs(fof); os.makedirs(tr)
        for f in os.listdir(scratch):
            shutil.move(os.path.join(scratch, f), os.path.join(tr if f == "tree.hdf5" else fof, f))
    return remote


ARGS = ["--set", "LH", "--snaps-in", "56", "58", "60", "62", "--final", "64", "--identity",
        "--max-count-mismatch", "0.3", "--poll-s", "0.05", "--timeout-min", "0.02", "--min-free-gb", "0"]


def test_fetch_process_delete_resume_and_failure(tmp_path):
    tmp = str(tmp_path)
    remote = build_remote(tmp, ["LH_0", "LH_1", "LH_2"])
    root, out = os.path.join(tmp, "root"), os.path.join(tmp, "out")
    tr = LocalCopy(remote, root, fail=["LH_1/"])           # LH_1 never arrives
    fp.main(["--sims", "LH_0", "LH_1", "LH_2", "--root", root, "--out", out] + ARGS, transfer=tr)
    assert os.path.exists(os.path.join(out, "LH_LH_0.npz")) and os.path.exists(os.path.join(out, "LH_LH_2.npz"))
    assert not os.path.exists(os.path.join(out, "LH_LH_1.npz"))                 # failed sim isn't saved ...
    import json; assert "LH_1" in json.load(open(os.path.join(out, "failed_LH_list.json")))   # ... but is logged
    assert not os.path.exists(os.path.join(root, "LH", "LH_0"))                 # raw files deleted
    n_calls = len(tr.calls)
    tr2 = LocalCopy(remote, root)                                              # second run: resume, only LH_1 retried
    fp.main(["--sims", "LH_0", "LH_1", "LH_2", "--root", root, "--out", out] + ARGS, transfer=tr2)
    assert os.path.exists(os.path.join(out, "LH_LH_1.npz"))
    assert all("LH_1" in c[0] for c in tr2.calls)                              # LH_0 / LH_2 skipped entirely
    d = np.load(os.path.join(out, "LH_LH_1.npz"))
    assert "mdm_cut" in d.files and len(d["y"]) > 0


def test_dry_run_prints_commands_and_downloads_nothing(tmp_path, capsys):
    root = str(tmp_path / "root")
    fp.main(["--set", "LH", "--sims-from", "0", "--sims-to", "1", "--root", root, "--out", str(tmp_path / "o"),
             "--me", "11111111-2222-3333-4444-555555555555", "--dry-run"])
    out = capsys.readouterr().out
    assert out.count("DRY-RUN:") == 11                                          # tree + 9 input catalogs + z=0
    assert "/SubLink/IllustrisTNG/L25n256/LH/LH_0/tree.hdf5" in out and "groups_090.hdf5" in out