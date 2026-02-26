"""
Evaluate a trained model: compute metrics and optionally save report.
"""
import argparse
import os
import sys
import json
import yaml
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_system_sampler
from models import RealNVP, MAF
from evaluation.metrics import compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to .pt checkpoint")
    parser.add_argument("--n_eval", type=int, default=50000)
    parser.add_argument("--n_bins", type=int, default=100)
    parser.add_argument("--out", default=None, help="Save JSON report")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    system = data_cfg.get("system", "two_gaussians")
    input_dim = model_cfg.get("input_dim", 1)

    if model_cfg.get("type") == "maf":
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

    sampler = get_system_sampler(system)
    if system == "two_particle_2d":
        kw = {"seed": 42}
    else:
        kw = {"seed": 42, "x_min": data_cfg.get("x_min", -5), "x_max": data_cfg.get("x_max", 5)}
        if system == "particle_in_box":
            kw["L"] = data_cfg.get("box_L", 1.0)
            kw["n"] = 1
        elif system == "harmonic_oscillator":
            kw["omega"] = data_cfg.get("ho_omega", 1.0)
            kw["n"] = data_cfg.get("ho_n", 0)
        else:
            kw["mu1"] = data_cfg.get("gaussian_mu1", -1.0)
            kw["mu2"] = data_cfg.get("gaussian_mu2", 1.0)
            kw["sigma"] = data_cfg.get("gaussian_sigma", 0.5)

    true_samples = sampler(args.n_eval, **kw)
    if true_samples.ndim == 1:
        true_samples = true_samples.reshape(-1, 1)
    with torch.no_grad():
        gen_samples = model.sample(args.n_eval).numpy()

    metrics = compute_metrics(true_samples.squeeze(), gen_samples.squeeze(), n_bins=args.n_bins)
    print("Metrics:", json.dumps(metrics, indent=2))
    if args.out:
        report = {"checkpoint": args.checkpoint, "system": system, "n_eval": args.n_eval, "metrics": metrics}
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print("Report saved to", args.out)


if __name__ == "__main__":
    main()
