"""Merger-tree graph network (JAX, no PyG dependency).

Graph = main-branch spine (snapshots 0..TC) + merging side-branches (leaf nodes that send
messages into the spine node of the next snapshot). Message passing runs in topological
(time) order via lax.scan, so information from the earliest progenitor reaches the root in
exactly TC steps. Deeper side-branch subtrees must be summarised into the leaf features by
the data loader (see data_camels.py).

theta (the intervention variables) enters at every step and through FiLM at read-out.
"""
from __future__ import annotations
import numpy as np
import jax, jax.numpy as jnp
import optax
from dataclasses import dataclass, field


# ----------------------------------------------------------------------------- params
def _init_mlp(key, sizes):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        ps.append((jax.random.normal(k, (a, b)) * np.sqrt(2.0 / a), jnp.zeros(b)))
    return ps


def _mlp(ps, x):
    for i, (W, b) in enumerate(ps):
        x = x @ W + b
        if i < len(ps) - 1:
            x = jax.nn.gelu(x)
    return x


def _ln(x):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5)


def init_params(key, F, FE, G=3, D=48):
    ks = jax.random.split(key, 6)
    return dict(
        enc_main=_init_mlp(ks[0], [F, D, D]),
        enc_sec=_init_mlp(ks[1], [F, D, D]),
        msg=_init_mlp(ks[2], [D + FE, D, D]),
        step=_init_mlp(ks[3], [3 * D + 1 + G, 2 * D, D]),
        film=_init_mlp(ks[4], [G, D, 2 * D]),
        head=_init_mlp(ks[5], [D + G, D, 1]),
    )


def forward(p, b, use_sec=True):
    """b: dict of standardised arrays. Returns logits [B]."""
    th = b["theta"]
    em = _mlp(p["enc_main"], b["main_x"])                       # [B,T,D]
    es = _mlp(p["enc_sec"], b["sec_x"])                         # [B,TC,S,D]
    ms = _mlp(p["msg"], jnp.concatenate([es, b["sec_e"]], -1))
    m = b["sec_m"][..., None] * (1.0 if use_sec else 0.0)
    ms = (ms * m).sum(2)                                        # [B,TC,D]

    def step(h, inp):
        e_t, m_t, dt_t = inp
        u = jnp.concatenate([_ln(h), e_t, m_t, dt_t, th], -1)
        return h + _mlp(p["step"], u), None

    xs = (em[:, 1:].swapaxes(0, 1), ms.swapaxes(0, 1), b["main_dt"].swapaxes(0, 1))
    hT, _ = jax.lax.scan(step, em[:, 0], xs)
    g, bb = jnp.split(_mlp(p["film"], th), 2, -1)
    z = _ln(hT) * (1 + g) + bb
    return _mlp(p["head"], jnp.concatenate([z, th], -1))[:, 0]


# ----------------------------------------------------------------------------- data
@dataclass
class Scaler:
    mu: np.ndarray
    sd: np.ndarray
    emu: np.ndarray
    esd: np.ndarray
    col_mask: np.ndarray       # 1 = feature visible (0 hides baryons for the IC-only model)

    @staticmethod
    def fit(d, col_mask):
        x = d["main_x"].reshape(-1, d["main_x"].shape[-1])
        e = d["sec_e"][d["sec_m"] > 0]
        e = e if len(e) else np.zeros((2, d["sec_e"].shape[-1]))
        return Scaler(x.mean(0), x.std(0) + 1e-6, e.mean(0), e.std(0) + 1e-6, np.asarray(col_mask, np.float32))

    def apply(self, d):
        o = dict(d)
        o["main_x"] = ((d["main_x"] - self.mu) / self.sd * self.col_mask).astype(np.float32)
        o["sec_x"] = ((d["sec_x"] - self.mu) / self.sd * self.col_mask * d["sec_m"][..., None]).astype(np.float32)
        o["sec_e"] = ((d["sec_e"] - self.emu) / self.esd * d["sec_m"][..., None]).astype(np.float32)
        o["main_dt"] = (d["main_dt"] / 2.0).astype(np.float32)
        return o


def _take(d, idx):
    return {k: v[idx] for k, v in d.items()}


@dataclass
class Config:
    D: int = 48
    lr: float = 2e-3
    wd: float = 1e-4
    epochs: int = 30
    bs: int = 512
    patience: int = 6
    use_sec: bool = True
    col_mask: tuple = (1,) * 9
    theta_noise: float = 0.0   # optional theta-jitter regulariser


class Model:
    """One network. Ensemble = list of Model."""

    def __init__(self, params, scaler, cfg):
        self.params, self.scaler, self.cfg = params, scaler, cfg
        self._f = jax.jit(lambda p, b: forward(p, b, cfg.use_sec))

    def logits(self, d, theta=None, chunk=8192):
        d = dict(d)
        if theta is not None:
            d["theta"] = np.asarray(theta, np.float32)
        s = self.scaler.apply(d)
        n = len(s["theta"])
        out = [np.asarray(self._f(self.params, _take(s, slice(i, i + chunk)))) for i in range(0, n, chunk)]
        return np.concatenate(out)

    def proba(self, d, theta=None):
        return 1 / (1 + np.exp(-self.logits(d, theta)))


def fit(train, ytr, val, yval, cfg: Config, seed=0, boot_groups=None, verbose=False):
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(ytr))
    if boot_groups is not None:       # bootstrap over simulation boxes (cosmic-variance aware)
        g = np.unique(boot_groups)
        pick = rng.choice(g, len(g), replace=True)
        idx_all = np.concatenate([np.where(boot_groups == k)[0] for k in pick])
    sc = Scaler.fit(train, cfg.col_mask)
    tr, va = sc.apply(train), sc.apply(val)
    F, FE = tr["main_x"].shape[-1], tr["sec_e"].shape[-1]
    params = init_params(jax.random.PRNGKey(seed), F, FE, tr["theta"].shape[-1], cfg.D)
    steps = cfg.epochs * (len(idx_all) // cfg.bs + 1)
    opt = optax.adamw(optax.cosine_decay_schedule(cfg.lr, steps), weight_decay=cfg.wd)
    st = opt.init(params)

    def loss_fn(p, b, y):
        lg = forward(p, b, cfg.use_sec)
        return optax.sigmoid_binary_cross_entropy(lg, y).mean()

    @jax.jit
    def upd(p, st, b, y):
        l, g = jax.value_and_grad(loss_fn)(p, b, y)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    vloss = jax.jit(loss_fn)
    best, best_p, bad = 1e9, params, 0
    for ep in range(cfg.epochs):
        perm = rng.permutation(idx_all)
        for i in range(0, len(perm) - cfg.bs + 1, cfg.bs):
            bi = perm[i:i + cfg.bs]
            b = _take(tr, bi)
            if cfg.theta_noise > 0:
                b["theta"] = b["theta"] + rng.normal(0, cfg.theta_noise, b["theta"].shape).astype(np.float32)
            params, st, _ = upd(params, st, b, ytr[bi])
        vl = float(np.mean([vloss(params, _take(va, slice(i, i + 4096)), yval[i:i + 4096])
                            for i in range(0, len(yval), 4096)]))
        if verbose:
            print(f"  ep{ep:02d} val_nll={vl:.4f}")
        if vl < best - 1e-4:
            best, best_p, bad = vl, params, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    return Model(best_p, sc, cfg)


class Ensemble:
    def __init__(self, models):
        self.models = models

    def proba_all(self, d, theta=None):
        return np.stack([m.proba(d, theta) for m in self.models])

    def proba(self, d, theta=None):
        return self.proba_all(d, theta).mean(0)

    def delta(self, d, theta0, theta1):
        """Per-member counterfactual effect  p(theta1) - p(theta0), shape [K,N]."""
        return self.proba_all(d, theta1) - self.proba_all(d, theta0)


def fit_ensemble(train, ytr, val, yval, cfg, k=5, seed=0, boot_groups=None, verbose=False):
    return Ensemble([fit(train, ytr, val, yval, cfg, seed + i, boot_groups, verbose) for i in range(k)])
