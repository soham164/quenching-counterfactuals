"""Synthetic universe written in the processed-npz + parameter-file formats (real header formats) for end-to-end tests."""
import os, numpy as np
from cfq import synthetic as sy


def _write(path, ics, nz, th):
    sim = sy.simulate(ics, nz, th, th); b = sy.to_inputs(sim, th); n = len(th)
    np.savez(path, y=sim["y"], **b, mdm_cut=10 ** ics.logmh[:, -1], central_cut=ics.central, mstar_final=np.ones(n), sfr_final=np.ones(n))


def make(d, n_lh=16, n_per=700, n_ic=1200, seed=7):
    os.makedirs(d, exist_ok=True); rng = np.random.default_rng(seed)
    L = ["#Name  Omega_m sigma_8 A_SN1   A_AGN1  A_SN2   A_AGN2  seed"]
    for i in range(n_lh):
        ics, nz = sy.make_ics(n_per, rng), sy.make_noise(n_per, rng); t = rng.uniform(0, 1, 3)
        _write(f"{d}/LH_LH_{i}.npz", ics, nz, np.tile(t, (n_per, 1)))
        L.append(f"  LH_{i} {0.1 + 0.4 * t[2]:.5f} 0.8 {0.25 * 16 ** t[0]:.5f} {0.25 * 16 ** t[1]:.5f} 1.0 1.0 {i}")
    L += ["  LH_998 0.1 0.6 0.25 0.25 0.5 0.5 0", "  LH_999 0.5 1.0 4.0 4.0 2.0 2.0 0"]
    open(f"{d}/LH.txt", "w").write("\n".join(L))
    ics = sy.make_ics(n_ic, rng); fid = np.full((n_ic, 3), 0.5)
    for k in range(4):
        _write(f"{d}/BE_BE_{k}.npz", ics, sy.make_noise(n_ic, rng), fid)
    H = "#Name Omega0 sigma8 WindEnergyIn1e51erg RadioFeedbackFactor VariableWindVelFactor RadioFeedbackReiorientationFactor OmegaBaryon HubbleParam seed"
    P = [H, "1P_p1_0 0.3 0.8 3.6 1 7.4 20 0.049 0.6711 67"]
    _write(f"{d}/1P_1P_p1_0.npz", ics, sy.make_noise(n_ic, rng), fid)           # fiducial 1P sim (same ICs as the steps)
    _write(f"{d}/1P_1P_p3_0.npz", ics, sy.make_noise(n_ic, rng), fid)           # a second copy name, as in the real folder
    P.append("1P_p3_0 0.3 0.8 3.6 1 7.4 20 0.049 0.6711 67")

    def step(nm, slot, v, vals):
        th = fid.copy(); th[:, slot] = v
        _write(f"{d}/1P_1P_{nm}.npz", ics, sy.make_noise(n_ic, rng), th)
        P.append(f"1P_{nm} " + " ".join(map(str, vals)) + " 0.049 0.6711 67")
    step("p3_n2", 0, 0.0, [0.3, 0.8, 0.9, 1, 7.4, 20]); step("p3_2", 0, 1.0, [0.3, 0.8, 14.4, 1, 7.4, 20])
    step("p4_n2", 1, 0.0, [0.3, 0.8, 3.6, 0.25, 7.4, 20]); step("p4_2", 1, 1.0, [0.3, 0.8, 3.6, 4.0, 7.4, 20])
    open(f"{d}/1P.txt", "w").write("\n".join(P))
    return d