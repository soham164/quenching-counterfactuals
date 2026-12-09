"""Download -> process -> delete raw, one simulation at a time. Resumable, unattended.

Uses only `globus transfer SRC DST --label X` and `globus ls` (both already verified on your machine).
Download completion is detected from the files themselves (exist, size stable, opens as HDF5), not from Globus.

Dry run (prints commands for the first sim only):
  python experiments\\fetch_and_process.py --set LH --sims-from 0 --sims-to 0 --dry-run
Real run (resumable; skips sims whose .npz already exists):
  python experiments\\fetch_and_process.py --set LH --sims-from 0 --sims-to 99
"""
import sys, os, argparse, shutil, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h5py
from cfq.pipeline import process_sim, required_files, delete_raw_files

CAMELS_DEFAULT = "58bdcd24-6590-11ec-9b60-f9dfb1abb183"


class GlobusTransfer:
    def __init__(self, camels, me, dest_prefix, exe, dry_run=False):
        self.camels, self.me, self.dest_prefix, self.exe, self.dry = camels, me, dest_prefix, exe, dry_run

    def submit(self, src_path, dst_rel, label):
        import subprocess
        cmd = [self.exe, "transfer", f"{self.camels}:{src_path}", f"{self.me}:{self.dest_prefix}/{dst_rel}", "--label", label]
        if self.dry:
            print("DRY-RUN:", " ".join(cmd)); return True
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"   transfer submit failed for {src_path}: {(r.stderr or r.stdout).strip()[:300]}")
        return r.returncode == 0

    def listing(self, path):
        import subprocess
        r = subprocess.run([self.exe, "ls", f"{self.camels}:{path}"], capture_output=True, text=True)
        return [l.strip() for l in r.stdout.splitlines() if l.strip()] if r.returncode == 0 else None


def ready(path):
    try:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False
        with h5py.File(path, "r"):
            pass
        return True
    except Exception:
        return False


def wait_ready(paths, timeout_s, poll_s):
    """True once every file exists, opens as HDF5 and its size was unchanged between two polls."""
    t0, last = time.time(), {}
    while True:
        ok = True
        for p in paths:
            if not ready(p):
                ok = False; last.pop(p, None); continue
            sz = os.path.getsize(p)
            if last.get(p) != sz:
                ok = False
            last[p] = sz
        if ok:
            return True
        if time.time() - t0 > timeout_s:
            return False
        time.sleep(poll_s)


def main(argv=None, transfer=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--sims-from", type=int, default=0)
    ap.add_argument("--sims-to", type=int, default=0)
    ap.add_argument("--sims", nargs="*", help="explicit sim names (overrides --sims-from/--sims-to), e.g. 1P_p3_n2")
    ap.add_argument("--root", default=os.path.join(os.path.expanduser("~"), "Documents", "camels_data"))
    ap.add_argument("--out", default="processed")
    ap.add_argument("--me", default="")
    ap.add_argument("--me-file", default=os.path.join(os.path.expanduser("~"), "pp2", "me.txt"))
    ap.add_argument("--camels", default=CAMELS_DEFAULT)
    ap.add_argument("--dest-prefix", default="/~/camels_data", help="path as seen by YOUR Globus endpoint")
    ap.add_argument("--suite-path", default="IllustrisTNG/L25n256")
    ap.add_argument("--snaps-in", type=int, nargs="+", default=[56, 58, 60, 62, 64, 66, 68, 70, 72])
    ap.add_argument("--final", type=int, default=90)
    ap.add_argument("--timeout-min", type=float, default=30.0)
    ap.add_argument("--poll-s", type=float, default=15.0)
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--max-consecutive-fail", type=int, default=5)
    ap.add_argument("--max-count-mismatch", type=float, default=0.05)
    ap.add_argument("--identity", action="store_true")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="check with `globus ls` that the sim's files exist before downloading")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    sims = a.sims or [f"{a.set}_{i}" for i in range(a.sims_from, a.sims_to + 1)]
    if transfer is None:
        me = a.me or (open(a.me_file).read().strip() if os.path.exists(a.me_file) else "")
        exe = shutil.which("globus") or "globus"
        if not a.dry_run and not me:
            sys.exit("need your endpoint UUID: pass --me or put it in --me-file")
        transfer = GlobusTransfer(a.camels, me or "YOUR_ENDPOINT_ID", a.dest_prefix, exe, a.dry_run)
    fof, trl = f"/FOF_Subfind/{a.suite_path}/{a.set}", f"/SubLink/{a.suite_path}/{a.set}"
    files = required_files(a.snaps_in, a.final)
    failed, consec = {}, 0
    for k, sim in enumerate(sims):
        out_npz = os.path.join(a.out, f"{a.set}_{sim}.npz")
        if os.path.exists(out_npz):
            print(f"[{sim}] already processed, skipping"); continue
        d = os.path.join(a.root, a.set, sim)
        os.makedirs(d, exist_ok=True)
        if shutil.disk_usage(d).free / 1e9 < a.min_free_gb and not a.dry_run:
            sys.exit(f"STOP: less than {a.min_free_gb} GB free disk")
        if a.preflight and not a.dry_run:
            for sub, src in (("tree", f"{trl}/{sim}/"), ("cats", f"{fof}/{sim}/")):
                ls = transfer.listing(src)
                need = ["tree.hdf5"] if sub == "tree" else [f for f in files if f != "tree.hdf5"]
                if ls is None or any(n not in ls for n in need):
                    print(f"[{sim}] PREFLIGHT FAILED for {src}: listing={'error' if ls is None else 'missing files'}")
                    failed[sim] = "preflight"; break
            if sim in failed:
                consec += 1
                if consec >= a.max_consecutive_fail: sys.exit("too many consecutive failures, stopping")
                continue
        t0 = time.time()
        paths = []
        for f in files:
            dst = os.path.join(d, f)
            paths.append(dst)
            if ready(dst):
                continue                                   # already downloaded (resume)
            src = f"{trl}/{sim}/{f}" if f == "tree.hdf5" else f"{fof}/{sim}/{f}"
            transfer.submit(src, f"{a.set}/{sim}/{f}", f"{sim}_{f.split('.')[0]}")
        if a.dry_run:
            print("dry run: stopping after the first sim"); return
        if not wait_ready(paths, a.timeout_min * 60, a.poll_s):
            print(f"[{sim}] FAILED: files not complete after {a.timeout_min} min (will retry on next run)")
            failed[sim] = "timeout"; consec += 1
            if consec >= a.max_consecutive_fail: sys.exit("too many consecutive failures, stopping")
            continue
        res = process_sim(a.root, a.set, sim, a.out, a.snaps_in, a.final, identity=a.identity,
                          max_count_mismatch=a.max_count_mismatch, delete_raw=not a.keep_raw)
        if res["status"] == "saved":
            consec = 0
            print(f"   ({k+1}/{len(sims)}) {time.time()-t0:.0f}s")
        else:
            failed[sim] = res.get("reason", "skipped"); consec += 1
            delete_raw_files(d) if not a.keep_raw else None
            if consec >= a.max_consecutive_fail: sys.exit("too many consecutive failures, stopping")
    if failed:
        os.makedirs(a.out, exist_ok=True)
        tag = f"{a.sims_from}_{a.sims_to}" if not a.sims else "list"
        json.dump(failed, open(os.path.join(a.out, f"failed_{a.set}_{tag}.json"), "w"), indent=1)
        print("FAILED SIMS:", failed)
    print("done.")


if __name__ == "__main__":
    main()