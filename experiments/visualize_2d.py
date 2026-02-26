"""
2D density heatmaps and scatter for two_particle_2d system.
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import get_system_sampler
from models import RealNVP, MAF


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to 2D model checkpoint .pt")
    parser.add_argument("--n_plot", type=int, default=20000)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--out", default="plot_2d.png")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {})
    if model_cfg.get("input_dim", 1) != 2:
        print("Model is not 2D; use run_train with system=two_particle_2d")
        return
    model_type = model_cfg.get("type", "realnvp")
    if model_type == "maf":
        model = MAF(input_dim=2, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4))
    else:
        model = RealNVP(input_dim=2, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4), num_layers=model_cfg.get("num_layers", 2))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    sampler = get_system_sampler("two_particle_2d")
    true_samples = sampler(args.n_plot, seed=0)
    with torch.no_grad():
        gen_samples = model.sample(args.n_plot).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, data, title in [
        (axes[0], true_samples, "True P(x,y)"),
        (axes[1], gen_samples, "Generated"),
    ]:
        ax.hist2d(data[:, 0], data[:, 1], bins=args.bins, cmap="viridis")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close()
    print("Saved", args.out)


if __name__ == "__main__":
    main()
