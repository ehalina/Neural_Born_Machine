"""
Generators for Born distributions P(x) = |ψ(x)|².
ψ is used only to produce samples; we never expose ψ to the model.
"""
import numpy as np
from scipy import special
from typing import Tuple, Optional, Callable


def _normalize_density(x_grid: np.ndarray, p: np.ndarray) -> np.ndarray:
    dx = np.diff(x_grid)
    p_mid = (p[:-1] + p[1:]) / 2
    Z = np.sum(p_mid * dx)
    return p / Z if Z > 0 else p


# --- Particle in box: ψ_n(x) = √(2/L) sin(nπx/L), x ∈ [0, L] ---
def particle_in_box_psi(x: np.ndarray, L: float, n: int = 1) -> np.ndarray:
    out = np.zeros_like(x, dtype=complex)
    mask = (x >= 0) & (x <= L)
    out[mask] = np.sqrt(2 / L) * np.sin(n * np.pi * x[mask] / L)
    return out


def particle_in_box_density(x: np.ndarray, L: float, n: int = 1) -> np.ndarray:
    psi = particle_in_box_psi(x, L, n)
    return np.abs(psi) ** 2


def sample_particle_in_box(n_samples: int, L: float = 1.0, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Inverse CDF: F(x) = x/L - sin(2nπx/L)/(2nπ); solve by rejection or grid
    n_grid = 2000
    x_grid = np.linspace(0, L, n_grid)
    p = particle_in_box_density(x_grid, L, n)
    p = _normalize_density(x_grid, p)
    cdf = np.concatenate([[0], np.cumsum((p[:-1] + p[1:]) / 2 * np.diff(x_grid))])
    cdf /= cdf[-1]
    u = rng.uniform(0, 1, size=n_samples)
    return np.interp(u, cdf, x_grid).astype(np.float32)


# --- 1D Harmonic oscillator: ψ_n(x) ∝ H_n(x) exp(-x²/2) ---
def harmonic_oscillator_density(x: np.ndarray, n: int = 0, omega: float = 1.0) -> np.ndarray:
    # ψ_n ∝ H_n(√ω x) exp(-ω x²/2). For n=0: Gaussian.
    x_scaled = np.sqrt(omega) * x
    Hn = special.hermite(n)(x_scaled)
    psi = Hn * np.exp(-x_scaled**2 / 2)
    # norm for H_n: 1/sqrt(2^n n! sqrt(pi))
    norm = 1.0 / np.sqrt(2**n * special.factorial(n) * np.sqrt(np.pi))
    psi = psi * norm * (omega ** 0.25)
    return (np.abs(psi) ** 2).astype(np.float64)


def sample_harmonic_oscillator(
    n_samples: int, n: int = 0, omega: float = 1.0,
    x_min: float = -5.0, x_max: float = 5.0, seed: Optional[int] = None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_grid = 2000
    x_grid = np.linspace(x_min, x_max, n_grid)
    p = harmonic_oscillator_density(x_grid, n=n, omega=omega)
    p = _normalize_density(x_grid, p)
    cdf = np.concatenate([[0], np.cumsum((p[:-1] + p[1:]) / 2 * np.diff(x_grid))])
    cdf /= cdf[-1]
    u = rng.uniform(0, 1, size=n_samples)
    return np.interp(u, cdf, x_grid).astype(np.float32)


# --- Two Gaussians superposition: ψ = (ψ₁ + ψ₂)/√2, P ∝ |ψ₁+ψ₂|² ---
def two_gaussians_density(
    x: np.ndarray,
    mu1: float = -1.0, mu2: float = 1.0, sigma: float = 0.5
) -> np.ndarray:
    psi1 = np.exp(-((x - mu1) ** 2) / (2 * sigma**2))
    psi2 = np.exp(-((x - mu2) ** 2) / (2 * sigma**2))
    psi = (psi1 + psi2) / np.sqrt(2)
    return (np.abs(psi) ** 2).astype(np.float64)


def sample_two_gaussians(
    n_samples: int,
    mu1: float = -1.0, mu2: float = 1.0, sigma: float = 0.5,
    x_min: float = -5.0, x_max: float = 5.0, seed: Optional[int] = None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_grid = 2000
    x_grid = np.linspace(x_min, x_max, n_grid)
    p = two_gaussians_density(x_grid, mu1, mu2, sigma)
    p = _normalize_density(x_grid, p)
    cdf = np.concatenate([[0], np.cumsum((p[:-1] + p[1:]) / 2 * np.diff(x_grid))])
    cdf /= cdf[-1]
    u = rng.uniform(0, 1, size=n_samples)
    return np.interp(u, cdf, x_grid).astype(np.float32)


# --- Superposition: ψ = (ψ₁ + ψ₂)/√2 (same as two_gaussians; alias for Stage 2) ---
def superposition_density(
    x: np.ndarray,
    mu1: float = -1.0, mu2: float = 1.0, sigma: float = 0.5
) -> np.ndarray:
    return two_gaussians_density(x, mu1, mu2, sigma)


def sample_superposition(
    n_samples: int,
    mu1: float = -1.0, mu2: float = 1.0, sigma: float = 0.5,
    x_min: float = -5.0, x_max: float = 5.0, seed: Optional[int] = None
) -> np.ndarray:
    return sample_two_gaussians(n_samples, mu1, mu2, sigma, x_min, x_max, seed)


# --- 2D: two-particle correlated Gaussian (Stage 3) ---
def two_particle_2d_density(
    xy: np.ndarray,  # (N, 2)
    mu: np.ndarray = np.array([0.0, 0.0]),
    cov: Optional[np.ndarray] = None
) -> np.ndarray:
    if cov is None:
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    from scipy.stats import multivariate_normal
    rv = multivariate_normal(mu, cov)
    return rv.pdf(xy).astype(np.float64)


def sample_two_particle_2d(
    n_samples: int,
    mu: np.ndarray = np.array([0.0, 0.0]),
    cov: Optional[np.ndarray] = None,
    seed: Optional[int] = None
) -> np.ndarray:
    if cov is None:
        cov = np.array([[1.0, 0.5], [0.5, 1.0]])
    rng = np.random.default_rng(seed)
    from scipy.stats import multivariate_normal
    return multivariate_normal.rvs(mu, cov, size=n_samples, random_state=rng).astype(np.float32)


def get_system_sampler(system: str) -> Callable:
    f = {
        "particle_in_box": sample_particle_in_box,
        "harmonic_oscillator": sample_harmonic_oscillator,
        "two_gaussians": sample_two_gaussians,
        "superposition": sample_superposition,
        "two_particle_2d": sample_two_particle_2d,
    }
    if system not in f:
        raise ValueError(f"Unknown system: {system}. Choose from {list(f.keys())}")
    return f[system]


def list_systems() -> list:
    return ["particle_in_box", "harmonic_oscillator", "two_gaussians", "superposition", "two_particle_2d"]
