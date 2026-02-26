"""
Plot true density vs learned density and samples for 1D Born systems.
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generators import (
    particle_in_box_density,
    harmonic_oscillator_density,
    two_gaussians_density,
    get_system_sampler,
)
from models import RealNVP, MAF
from evaluation.metrics import compute_metrics


def get_true_density(system: str, x: np.ndarray, config: dict) -> np.ndarray:
    if system == "particle_in_box":
        L = config.get("box_L", 1.0)
        n = config.get("ho_n", 1)
        return particle_in_box_density(x, L, n)
    if system == "harmonic_oscillator":
        return harmonic_oscillator_density(x, n=config.get("ho_n", 0), omega=config.get("ho_omega", 1.0))
    if system in ("two_gaussians", "superposition"):
        return two_gaussians_density(
            x,
            mu1=config.get("gaussian_mu1", -1.0),
            mu2=config.get("gaussian_mu2", 1.0),
            sigma=config.get("gaussian_sigma", 0.5),
        )
    raise ValueError(system)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to model checkpoint .pt")
    parser.add_argument("--system", default="two_gaussians")
    parser.add_argument("--n_plot", type=int, default=50000)
    parser.add_argument("--bins", type=int, default=80)
    parser.add_argument("--out", default="plot_1d.png")
    parser.add_argument("--x_min", type=float, default=-4)
    parser.add_argument("--x_max", type=float, default=4)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    system = data_cfg.get("system", args.system)
    input_dim = model_cfg.get("input_dim", 1)

    if model_cfg.get("type", "realnvp") == "maf":
        model = MAF(
            input_dim=input_dim,
            hidden_dim=model_cfg.get("hidden_dim", 64),
            num_blocks=model_cfg.get("num_blocks", 4),
        )
    else:
        model = RealNVP(
            input_dim=input_dim,
            hidden_dim=model_cfg.get("hidden_dim", 64),
            num_blocks=model_cfg.get("num_blocks", 4),
            num_layers=model_cfg.get("num_layers", 2),
        )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_grid = np.linspace(args.x_min, args.x_max, 500)
    cfg = {**data_cfg, "ho_omega": data_cfg.get("ho_omega", 1.0), "ho_n": data_cfg.get("ho_n", 0),
           "gaussian_mu1": data_cfg.get("gaussian_mu1", -1.0), "gaussian_mu2": data_cfg.get("gaussian_mu2", 1.0),
           "gaussian_sigma": data_cfg.get("gaussian_sigma", 0.5), "box_L": data_cfg.get("box_L", 1.0)}
    true_density = get_true_density(system, x_grid, cfg)
    true_density = true_density / (np.trapz(true_density, x_grid))

    with torch.no_grad():
        gen = model.sample(args.n_plot).numpy().squeeze()

    sampler = get_system_sampler(system)
    data_kw = {"seed": 0, "x_min": args.x_min, "x_max": args.x_max}
    if system == "particle_in_box":
        data_kw["L"] = cfg.get("box_L", 1.0)
        data_kw["n"] = 1
    else:
        data_kw["mu1"] = cfg.get("gaussian_mu1", -1.0)
        data_kw["mu2"] = cfg.get("gaussian_mu2", 1.0)
        data_kw["sigma"] = cfg.get("gaussian_sigma", 0.5)
        if system == "harmonic_oscillator":
            data_kw["omega"] = cfg.get("ho_omega", 1.0)
            data_kw["n"] = cfg.get("ho_n", 0)
    true_samples = sampler(args.n_plot, **data_kw)
    metrics = compute_metrics(true_samples, gen, n_bins=args.bins)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax1, ax2 = axes
    ax1.plot(x_grid, true_density, label="True P(x)", color="C0")
    ax1.hist(gen, bins=args.bins, range=(args.x_min, args.x_max), density=True, alpha=0.6, label="Generated", color="C1")
    ax1.set_xlabel("x")
    ax1.set_ylabel("Density")
    ax1.legend()
    ax1.set_title("True vs learned density")

    ax2.hist(true_samples, bins=args.bins, range=(args.x_min, args.x_max), density=True, alpha=0.5, label="True samples", color="C0")
    ax2.hist(gen, bins=args.bins, range=(args.x_min, args.x_max), density=True, alpha=0.5, label="Generated", color="C1")
    ax2.set_xlabel("x")
    ax2.set_ylabel("Density")
    ax2.legend()
    ax2.set_title("Sample comparison")

    text = "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items())
    fig.text(0.99, 0.5, text, fontsize=8, va="center", ha="right")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close()
    print("Metrics:", metrics)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
