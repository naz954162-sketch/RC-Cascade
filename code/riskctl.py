"""Calibration, conformal risk control (CRC) and the edge-cloud cascade.

CRC (Angelopoulos et al., ICLR 2024): for losses L_i(lam) in [0, B] that are non-increasing
in lam and exchangeable calibration/test units, choosing
    lam_hat = inf{ lam : n/(n+1) * Rhat_n(lam) + B/(n+1) <= alpha }
gives E[L_{n+1}(lam_hat)] <= alpha.
"""
import numpy as np


# ---------------------------------------------------------------- calibration
def softmax_topk(vals, lse=None, T=1.0):
    """Probabilities over the stored top-k logits at temperature T, renormalised over the
    top-k. The probability mass outside the top-k at T=1 (exp(logsumexp_topk - lse)) is
    reported separately to show that this truncation is negligible."""
    z = vals.astype(np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def tail_mass(vals, lse):
    v = vals.astype(np.float64)
    m = v.max(1, keepdims=True)
    lse_k = (m[:, 0] + np.log(np.exp(v - m).sum(1)))
    return 1.0 - np.exp(lse_k - lse)


def nll_temperature(vals_list, lse_list, gold_list, grid=np.linspace(0.5, 3.0, 51)):
    """Global temperature minimising word-level NLL of the gold tag (gold outside top-k is
    assigned the residual mass)."""
    V = np.concatenate(vals_list); G = np.concatenate(gold_list)
    keep = G >= 0  # gold tag inside the stored top-k (outside: excluded from the fit)
    V, G = V[keep], G[keep]
    best = (np.inf, 1.0)
    for T in grid:
        P = softmax_topk(V, None, T)
        pg = P[np.arange(len(G)), G]
        nll = -np.log(np.clip(pg, 1e-12, 1)).mean()
        if nll < best[0]:
            best = (nll, T)
    return best[1]


def platt_fit(x, y, iters=500, lr=0.1):
    """1-D logistic regression y ~ sigmoid(a*x+b) by Newton steps (no sklearn dependency)."""
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        g = np.array([((p - y) * x).sum(), (p - y).sum()])
        w = p * (1 - p) + 1e-9
        H = np.array([[(w * x * x).sum(), (w * x).sum()], [(w * x).sum(), w.sum()]]) + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-8:
            break
    return a, b


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ece(conf, correct, n_bins=15):
    conf = np.asarray(conf); correct = np.asarray(correct, float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


# ---------------------------------------------------------------- CRC
def crc_threshold(Lmat, lams, alpha, B=1.0):
    """Lmat: (n, len(lams)) losses, non-increasing along lams (ascending).
    Returns the smallest lam whose adjusted empirical risk is <= alpha (or the largest lam)."""
    n = Lmat.shape[0]
    adj = n / (n + 1) * Lmat.mean(0) + B / (n + 1)
    ok = np.where(adj <= alpha)[0]
    return lams[ok[0]] if len(ok) else lams[-1], (ok[0] if len(ok) else len(lams) - 1)


def monotonize(Lmat):
    """Replace L(lam) by max_{lam' >= lam} L(lam'): non-increasing, and an upper bound."""
    return np.maximum.accumulate(Lmat[:, ::-1], axis=1)[:, ::-1]
