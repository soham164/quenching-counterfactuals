"""Synthetic galaxy-formation universe with *exactly computable* counterfactuals.

Purpose: validate the whole attribution pipeline where ground truth is known, before
touching CAMELS. A toy semi-analytic model (SAM) evolves a main-branch galaxy plus
merging side-branches under three feedback parameters theta = (A_SN, A_AGN, eps_SF).

Causal structure (mirrors a CAMELS paired-simulation design):
  ICs (halo assembly, mergers, environment)  -- theta-independent, shared across paired sims
  eps (process / chaotic noise)              -- independent across sims
  history H(theta, ICs, eps)  (baryons up to snapshot TC)   -- MEDIATOR
  outcome Y = quenched at z=0 (sSFR < 10^-10.4 / yr)
Theta acts on Y directly (post-cut evolution) and through H (pre-cut evolution).

Ground truth quantities (Monte-Carlo over eps):
  total effect  : p(Y|ICs,theta') - p(Y|ICs,theta)                    [history re-evolves]
  direct effect : p(Y|H_factual,theta') - p(Y|H_factual,theta)        [history held fixed]
  mediated      : total - direct
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

T = 12            # snapshots
TC = 8            # last observed snapshot index (inputs are snapshots 0..TC)
S = 2             # side-branch slots per snapshot
A_GRID = np.linspace(0.25, 1.0, T)
TIME = 13.8 * A_GRID ** 1.5          # Gyr (crude matter-dominated)
FB = 0.16
NSUB = 4
# node feature columns
LMS, LMG, LSFR, LMBH, LMH, LZ, FGAS, ENV, CEN = range(9)
F = 9
FE = 3            # edge features: log merger ratio, v_rel, dt of transition
BARYON_COLS = [LMS, LMG, LSFR, LMBH, LZ, FGAS]
QUENCH_LSSFR = -10.4
SIGMA_PROC = 0.45
CODES = ("A", "B")


def phys(theta: np.ndarray, code: str = "A"):
    th = np.clip(theta, 0.0, 1.0)
    a_sn = 4.0 ** (2 * th[:, 0] - 1)
    a_agn = 4.0 ** (2 * th[:, 1] - 1)
    eff = 3.0 ** (2 * th[:, 2] - 1)
    return a_sn, a_agn, eff


@dataclass
class ICs:
    logmh: np.ndarray        # [N,T] halo mass history (pre-cut scatter, smooth afterwards)
    central: np.ndarray      # [N]
    env: np.ndarray          # [N]
    t_inf: np.ndarray        # [N] snapshot of infall for satellites (T if central)
    sec_present: np.ndarray  # [N,TC,S]
    sec_ratio: np.ndarray    # [N,TC,S]
    sec_vrel: np.ndarray     # [N,TC,S]

    def __len__(self):
        return len(self.central)

    def tile(self, m: int) -> "ICs":
        return ICs(*[np.repeat(getattr(self, f), m, axis=0) for f in self.__dataclass_fields__])


@dataclass
class Noise:
    eps: np.ndarray          # [N,T-1] process noise
    fut_present: np.ndarray  # [N,T-1-TC,S] future (unobserved) mergers
    fut_ratio: np.ndarray
    fut_vrel: np.ndarray
    sec_scatter: np.ndarray  # [N,T-1,S] scatter of side-branch baryon content

    def tile(self, m: int) -> "Noise":
        return Noise(*[np.repeat(getattr(self, f), m, axis=0) for f in self.__dataclass_fields__])


def make_ics(n: int, rng: np.random.Generator) -> ICs:
    lmf = rng.uniform(10.6, 13.4, n)
    p_cen = 0.45 + 0.45 * (lmf - 10.6) / 2.8
    central = (rng.random(n) < p_cen).astype(float)
    env = rng.normal(0, 1, n) + 0.9 * (1 - central)
    beta = rng.uniform(0.8, 3.5, n)
    base = lmf[:, None] + np.log10(np.exp(-beta[:, None] * (1 - A_GRID[None, :])))
    scatter = np.cumsum(rng.normal(0, 0.03, (n, T)), axis=1) * 0.5
    scatter[:, TC + 1:] = scatter[:, [TC]]
    logmh = base + scatter
    t_inf = np.where(central > 0.5, T, rng.integers(2, TC + 1, n))
    p = np.array([0.30, 0.10])[None, None, :] * (1.4 - A_GRID[:TC][None, :, None])
    present = rng.random((n, TC, S)) < p
    ratio = 10 ** rng.uniform(-1.5, -0.3, (n, TC, S))
    vrel = rng.normal(0, 1, (n, TC, S))
    return ICs(logmh, central, env, t_inf.astype(int), present, ratio, vrel)


def make_noise(n: int, rng: np.random.Generator) -> Noise:
    nf = T - 1 - TC
    p = np.array([0.20, 0.06])[None, None, :] * np.ones((n, nf, S))
    return Noise(
        eps=rng.normal(0, 1, (n, T - 1)),
        fut_present=rng.random((n, nf, S)) < p,
        fut_ratio=10 ** rng.uniform(-1.5, -0.3, (n, nf, S)),
        fut_vrel=rng.normal(0, 1, (n, nf, S)),
        sec_scatter=rng.normal(0, 0.25, (n, T - 1, S)),
    )


def _sec_props(lmh_sec, a_sn, eff, scat, code):
    """Baryon content of a merging side-branch (depends on theta)."""
    mh = 10 ** lmh_sec
    fstar = 0.03 * (mh / 1e11) ** 0.3 / (1 + 0.15 * a_sn) * 10 ** scat
    ms = mh * FB * fstar * 3
    mg = mh * FB * 0.12 * (1 + 0.4 * eff) / (1 + 0.5 * a_sn) * 10 ** scat
    sfr = mg * eff / 1.5 / 1e9
    mbh = 10 ** (-3.8) * ms
    return ms, mg, sfr, mbh


def simulate(ics: ICs, noise: Noise, theta_pre: np.ndarray, theta_post: np.ndarray,
             code: str = "A") -> dict:
    """Evolve all halos. Transitions into snapshots <=TC use theta_pre, later ones theta_post."""
    n = len(ics)
    lmh = ics.logmh
    obs = np.zeros((n, T, F))
    sec_x = np.zeros((n, TC, S, F))
    sec_e = np.zeros((n, TC, S, FE))
    sec_m = np.zeros((n, TC, S))

    Mh0 = 10 ** lmh[:, 0]
    Mg = FB * Mh0 * 0.25
    Ms = FB * Mh0 * 0.02
    Mbh = np.full(n, 10 ** 4.5)
    Mhot = np.zeros(n)               # UNOBSERVED hot-halo reservoir: memory only history reveals
    sfr_rate = Mg * 1.0 / 1.5 / 1e9  # Msun/yr

    def record(k, sfr_yr, Mh):
        obs[:, k, LMS] = np.log10(Ms + 1)
        obs[:, k, LMG] = np.log10(Mg + 1)
        obs[:, k, LSFR] = np.log10(sfr_yr + 1e-6)
        obs[:, k, LMBH] = np.log10(Mbh + 1)
        obs[:, k, LMH] = np.log10(Mh)
        obs[:, k, LZ] = np.log10(0.02 * (Ms / (Ms + Mg + 1)) ** 0.6 * (1 + 0.05 * np.log10(Ms + 1)))
        obs[:, k, FGAS] = Mg / (Mg + Ms + 1)
        obs[:, k, ENV] = ics.env
        obs[:, k, CEN] = ics.central

    record(0, sfr_rate, Mh0)
    for k in range(1, T):
        theta = theta_pre if k <= TC else theta_post
        a_sn, a_agn, eff = phys(theta, code)
        dt = TIME[k] - TIME[k - 1]
        Mh_prev, Mh_new = 10 ** lmh[:, k - 1], 10 ** lmh[:, k]
        sat_after = (ics.central < 0.5) & (k >= ics.t_inf)
        dMh = np.maximum(Mh_new - Mh_prev, 0) * np.where(sat_after, 0.35, 1.0)
        t = k - 1                       # side-branch snapshot merging into main at k
        if t < TC:
            pres, ratio, vrel = ics.sec_present[:, t], ics.sec_ratio[:, t], ics.sec_vrel[:, t]
        else:
            pres, ratio, vrel = (noise.fut_present[:, t - TC], noise.fut_ratio[:, t - TC],
                                 noise.fut_vrel[:, t - TC])
        scat = noise.sec_scatter[:, t]
        lmh_sec = np.log10(ratio * Mh_prev[:, None])
        boost = 1.0 + 4.0 * (pres * ratio).sum(1)
        h = dt / NSUB
        eps = noise.eps[:, t]
        env_s = np.where(sat_after, np.exp(-0.7 * np.maximum(ics.env, 0)), 1.0)
        for s in range(NSUB):
            Mh_s = Mh_prev + dMh * (s + 0.5) / NSUB
            cool = 0.15 + 0.85 / (1 + (Mh_s / 1e12) ** 1.2)
            x = a_agn * (Mbh / (Mh_s * 10 ** -5.6)) ** 1.5
            power = 2.0 if code == "A" else 3.0          # code B: sharper, duty-cycled AGN
            agn_supp = 1.0 / (1.0 + x ** power)
            if code == "A":
                eta = np.minimum(a_sn * 2.0 * (Mh_s / 1e11) ** -0.7, 20.0)
            else:
                eta = np.minimum(a_sn * 1.2 * (Mh_s / 1e11) ** -1.0, 20.0)
            prevent = 1.0 / (1.0 + 0.35 * eta)           # preventive stellar feedback
            inflow = (FB * dMh / NSUB * env_s * prevent
                      * np.exp(SIGMA_PROC * eps - SIGMA_PROC ** 2 / 2))
            f_hot = np.minimum(1.0 - cool + 0.1, 1.0)                               # massive halos accrete hot
            tau_c = 1.0 + 8.0 * (Mh_s / 1e12) ** 0.8
            cool_flow = np.minimum(Mhot, Mhot * h / tau_c) * agn_supp   # AGN heating throttles cooling
            Mhot = Mhot + inflow * f_hot - cool_flow
            sfr_h = np.minimum(eff * Mg / 1.5 * h, 0.9 * Mg)
            outflow = np.minimum(eta * sfr_h, np.maximum(0.9 * Mg - sfr_h, 0))
            dbh = np.minimum(3e-3 * Mg * (h / 1.5) * boost, Mbh * h / 0.15)
            a_eject = 150.0 if code == "A" else 220.0
            eject = np.minimum(a_agn * a_eject * dbh, np.maximum(0.8 * (Mg - sfr_h - outflow), 0))
            Mg = Mg + inflow * (1 - f_hot) + cool_flow - 0.7 * sfr_h - outflow - eject
            Ms = Ms + 0.7 * sfr_h
            Mbh = Mbh + dbh
            sfr_rate = sfr_h / h / 1e9
        ms_s, mg_s, sfr_s, mbh_s = _sec_props(lmh_sec, a_sn[:, None], eff[:, None], scat, code)
        if t < TC:
            for j in range(S):
                sec_m[:, t, j] = pres[:, j]
                sec_x[:, t, j, LMS] = np.log10(ms_s[:, j] + 1)
                sec_x[:, t, j, LMG] = np.log10(mg_s[:, j] + 1)
                sec_x[:, t, j, LSFR] = np.log10(sfr_s[:, j] + 1e-6)
                sec_x[:, t, j, LMBH] = np.log10(mbh_s[:, j] + 1)
                sec_x[:, t, j, LMH] = lmh_sec[:, j]
                sec_x[:, t, j, LZ] = np.log10(0.02 * (ms_s[:, j] / (ms_s[:, j] + mg_s[:, j] + 1)) ** 0.6)
                sec_x[:, t, j, FGAS] = mg_s[:, j] / (mg_s[:, j] + ms_s[:, j] + 1)
                sec_x[:, t, j, ENV] = ics.env
                sec_x[:, t, j, CEN] = 0.0
                sec_e[:, t, j, 0] = np.log10(ratio[:, j])
                sec_e[:, t, j, 1] = vrel[:, j]
                sec_e[:, t, j, 2] = dt
        for j in range(S):
            Mg = Mg + pres[:, j] * 0.6 * mg_s[:, j]
            Ms = Ms + pres[:, j] * ms_s[:, j]
            Mbh = Mbh + pres[:, j] * mbh_s[:, j]
        record(k, sfr_rate, Mh_new)

    lssfr = obs[:, T - 1, LSFR] - obs[:, T - 1, LMS]
    return dict(obs=obs, sec_x=sec_x, sec_e=sec_e, sec_m=sec_m,
                y=(lssfr < QUENCH_LSSFR).astype(np.float32), lssfr=lssfr)


def to_inputs(sim: dict, theta: np.ndarray) -> dict:
    """Observed (<=TC) tree inputs for the models. Nothing after TC leaks in."""
    dts = np.diff(TIME[: TC + 1])
    main_dt = np.broadcast_to(dts[None, :, None], (len(theta), TC, 1)).astype(np.float32)
    return dict(main_x=sim["obs"][:, : TC + 1].astype(np.float32),
                main_dt=main_dt,
                sec_x=sim["sec_x"].astype(np.float32),
                sec_e=sim["sec_e"].astype(np.float32),
                sec_m=sim["sec_m"].astype(np.float32),
                theta=theta.astype(np.float32))


def run_boxes(n_boxes: int, n_halo: int, seed: int, code: str = "A"):
    """Many independent 'boxes' (own ICs seed, own theta) -- analog of the CAMELS LH set."""
    rng = np.random.default_rng(seed)
    parts, ys, box_id, meta = [], [], [], []
    for b in range(n_boxes):
        ics = make_ics(n_halo, rng)
        noise = make_noise(n_halo, rng)
        th = np.tile(rng.uniform(0, 1, 3), (n_halo, 1))
        sim = simulate(ics, noise, th, th, code)
        parts.append(to_inputs(sim, th))
        ys.append(sim["y"]); box_id.append(np.full(n_halo, b))
        meta.append(dict(logmh=ics.logmh[:, -1], central=ics.central, env=ics.env))
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    meta = {k: np.concatenate([m[k] for m in meta]) for k in meta[0]}
    return cat, np.concatenate(ys), np.concatenate(box_id), meta
