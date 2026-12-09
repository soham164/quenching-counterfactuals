"""Metrics, baselines, ground-truth counterfactuals (synthetic) and paired-sim evaluation."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from . import synthetic as sy


# ------------------------------------------------------------------ classification metrics
def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def clf_metrics(p, y):
    return dict(auc=float(roc_auc_score(y, p)), prauc=float(average_precision_score(y, p)),
                brier=float(np.mean((p - y) ** 2)), ece=ece(p, y))


# ------------------------------------------------------------------ tabular baselines
def summary_features(d):
    """Hand-built summary features at the cut (what a non-graph baseline would use)."""
    x = d["main_x"]
    last, early = x[:, -1], x[:, 0]
    mrg = d["sec_m"]
    ratio = 10 ** d["sec_e"][..., 0] * mrg
    return np.concatenate([
        last, x[:, -3:].mean(1)[:, [sy.LSFR, sy.LMG]], last[:, [sy.LMBH]] - early[:, [sy.LMBH]],
        mrg.sum((1, 2))[:, None], ratio.max((1, 2))[:, None], ratio.sum((1, 2))[:, None]], 1)


def final_time_features(d):
    return d["main_x"][:, -1]


def halo_features(d):
    """theta-independent halo-level covariates only (same information the total-effect graph model may use):
    halo mass at cut / mid / first snapshot, central flag, and merger statistics from the side-branches."""
    x = d["main_x"]
    ratio = 10 ** d["sec_e"][..., 0] * d["sec_m"]
    mid = x.shape[1] // 2
    return np.concatenate([x[:, -1][:, [sy.LMH, sy.CEN]], x[:, [0, mid], sy.LMH], d["sec_m"].sum((1, 2))[:, None],
                           ratio.max((1, 2))[:, None], ratio.sum((1, 2))[:, None]], 1)


class Tabular:
    """Baseline p(y | features, theta). kind in {'logreg','gbt','mlp'}; feats in {'summary','final','halo'}."""

    def __init__(self, kind="gbt", feats="summary"):
        self.kind = kind
        self.fe = {"summary": summary_features, "final": final_time_features, "halo": halo_features}[feats]

    def _X(self, d, theta=None):
        th = d["theta"] if theta is None else theta
        return np.concatenate([self.fe(d), th], 1)

    def fit(self, d, y):
        X = self._X(d)
        if self.kind == "logreg":
            self.sc = StandardScaler().fit(X)
            self.m = LogisticRegression(max_iter=500, C=1.0).fit(self.sc.transform(X), y)
        elif self.kind == "mlp":
            from sklearn.neural_network import MLPClassifier
            self.sc = StandardScaler().fit(X)
            self.m = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=300, early_stopping=True, random_state=0).fit(self.sc.transform(X), y)
        else:
            self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=24,
                                                    early_stopping=True, random_state=0).fit(X, y)
        return self

    def proba(self, d, theta=None):
        X = self._X(d, theta)
        X = self.sc.transform(X) if self.kind in ("logreg", "mlp") else X
        return self.m.predict_proba(X)[:, 1]


# ------------------------------------------------------------------ ground-truth counterfactuals
def mc_truth(ics, theta0, theta1, mode, noise_factual=None, m=48, seed=0, code="A"):
    """Monte-Carlo truth for per-galaxy effects, theta1 vs theta0.

    mode='total'  : history re-evolves under theta1 (ICs fixed, all noise resampled)
    mode='direct' : factual pre-cut noise kept (=> factual history), theta switched only
                    for post-cut evolution; post-cut noise and future mergers resampled.
    Returns p0, p1 arrays [N] (mean over m draws).
    """
    rng = np.random.default_rng(seed)
    n = len(ics)
    big = ics.tile(m)
    th0, th1 = np.repeat(theta0, m, 0), np.repeat(theta1, m, 0)
    nz = sy.make_noise(n * m, rng)
    if mode == "direct":
        pre = noise_factual.tile(m)
        nz.eps[:, : sy.TC] = pre.eps[:, : sy.TC]
        nz.sec_scatter[:, : sy.TC] = pre.sec_scatter[:, : sy.TC]
        y1 = sy.simulate(big, nz, th0, th1, code)["y"]       # pre: factual theta, post: theta'
        y0 = sy.simulate(big, nz, th0, th0, code)["y"]
    else:
        y1 = sy.simulate(big, nz, th1, th1, code)["y"]
        y0 = sy.simulate(big, nz, th0, th0, code)["y"]
    return y0.reshape(n, m).mean(1), y1.reshape(n, m).mean(1)


# ------------------------------------------------------------------ comparison metrics
def delta_metrics(d_hat, d_true, thr=0.08):
    """Galaxy-level agreement between estimated and true effects."""
    r = float(np.corrcoef(d_hat, d_true)[0, 1]) if d_hat.std() > 0 and d_true.std() > 0 else float("nan")
    A = np.stack([d_hat, np.ones_like(d_hat)], 1)
    slope = float(np.linalg.lstsq(A, d_true, rcond=None)[0][0])
    big = np.abs(d_true) > thr
    sign = float((np.sign(d_hat[big]) == np.sign(d_true[big])).mean()) if big.any() else float("nan")
    return dict(pearson=r, mae=float(np.abs(d_hat - d_true).mean()), bias=float((d_hat - d_true).mean()),
                calib_slope=slope, sign_acc=sign)


def binned_attribution(delta, bins_var, edges):
    """A(bin) = mean |delta| per bin (population-level attribution conditioned on a variable)."""
    idx = np.digitize(bins_var, edges) - 1
    return np.array([np.abs(delta[idx == b]).mean() if (idx == b).sum() > 5 else np.nan
                     for b in range(len(edges) - 1)])


def interval_coverage(d_samples, d_true, z=1.645, extra=0.0):
    """Coverage of mean +- z*std (+ conformal inflation `extra`) over ensemble members."""
    mu, sd = d_samples.mean(0), d_samples.std(0)
    lo, hi = mu - z * sd - extra, mu + z * sd + extra
    return float(((d_true >= lo) & (d_true <= hi)).mean())


def conformal_extra(d_samples, d_true, alpha=0.1):
    """Split-conformal inflation: quantile of |truth - mean| / scale on a calibration set."""
    mu = d_samples.mean(0)
    return float(np.quantile(np.abs(d_true - mu), 1 - alpha))