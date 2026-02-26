import numpy as np
import torch
from typing import Tuple, Optional, Dict


def _histogram_1d(
    samples: np.ndarray,
    bins: int,
    range_lim: Tuple[float, float],
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    hist, edges = np.histogram(samples, bins=bins, range=range_lim, weights=weights, density=True)
    return hist, edges


def kl_divergence(
    p_hist: np.ndarray,
    q_hist: np.ndarray,
    eps: float = 1e-10,
) -> float:
    p = p_hist + eps
    q = q_hist + eps
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(p * (np.log(p) - np.log(q)))


def js_divergence(
    p_hist: np.ndarray,
    q_hist: np.ndarray,
    eps: float = 1e-10,
) -> float:
    p = p_hist + eps
    q = q_hist + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (np.sum(p * (np.log(p) - np.log(m))) + np.sum(q * (np.log(q) - np.log(m))))


def wasserstein_distance(samples_true: np.ndarray, samples_gen: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance as wd
    if samples_true.ndim == 1:
        return float(wd(samples_true, samples_gen))
    return float(wd(samples_true.flatten(), samples_gen.flatten()))


def histogram_overlap(p_hist: np.ndarray, q_hist: np.ndarray, eps: float = 1e-10) -> float:
    p = p_hist + eps
    q = q_hist + eps
    p = p / p.sum()
    q = q / q.sum()
    return np.sum(np.minimum(p, q))


def mmd(
    X: np.ndarray,
    Y: np.ndarray,
    kernel: str = "rbf",
    gamma: Optional[float] = None,
) -> float:
    """MMD with RBF kernel."""
    if gamma is None:
        gamma = 1.0 / (X.shape[1] if X.ndim > 1 else 1.0)
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    XX = np.exp(-gamma * ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    YY = np.exp(-gamma * ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2))
    XY = np.exp(-gamma * ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2))
    n, m = len(X), len(Y)
    return float(XX.mean() + YY.mean() - 2 * XY.mean())


def compute_metrics(
    true_samples: np.ndarray,
    gen_samples: np.ndarray,
    true_density_fn=None,
    n_bins: int = 100,
    range_lim: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Compute KL, JS, W, overlap, MMD. 2D: only W and MMD."""
    true_samples = np.atleast_1d(true_samples)
    gen_samples = np.atleast_1d(gen_samples)
    if true_samples.ndim > 1:
        return {
            "wasserstein": wasserstein_distance(true_samples, gen_samples),
            "mmd": mmd(true_samples, gen_samples),
        }
    if range_lim is None:
        lo = min(true_samples.min(), gen_samples.min())
        hi = max(true_samples.max(), gen_samples.max())
        range_lim = (lo - 0.01 * (hi - lo), hi + 0.01 * (hi - lo))
    hist_true, edges = _histogram_1d(true_samples, n_bins, range_lim)
    hist_gen, _ = _histogram_1d(gen_samples, n_bins, range_lim)
    hist_true = hist_true / (hist_true.sum() * np.diff(edges)).clip(1e-10)
    hist_gen = hist_gen / (hist_gen.sum() * np.diff(edges)).clip(1e-10)
    p = hist_true * np.diff(edges)
    q = hist_gen * np.diff(edges)
    p, q = p / p.sum(), q / q.sum()
    return {
        "kl": kl_divergence(hist_true, hist_gen),
        "js": js_divergence(hist_true, hist_gen),
        "wasserstein": wasserstein_distance(true_samples, gen_samples),
        "histogram_overlap": histogram_overlap(hist_true, hist_gen),
        "mmd": mmd(true_samples, gen_samples),
    }
