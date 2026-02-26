#!/usr/bin/env python3
"""
Train a generative model on Born distribution samples.
Usage: python run_train.py [--config config/default.yaml] [--system two_gaussians] [--model maf]
"""
import argparse
import os
import yaml
import torch
import numpy as np

from data import get_system_sampler
from data.materials_project import load_mp_dataset
from models import RealNVP, MAF
from training import Trainer


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--system", default=None)
    parser.add_argument("--model", default=None, choices=["realnvp", "maf"])
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.system is not None:
        config["data"]["system"] = args.system
    if args.model is not None:
        config["model"]["type"] = args.model
    if args.n_samples is not None:
        config["data"]["n_samples"] = args.n_samples
    if args.run_name is not None:
        config["run_name"] = args.run_name

    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    system = config["data"]["system"]
    n_samples = config["data"].get("n_samples", 100_000)

    if system == "materials_project":
        train_data = load_mp_dataset(
            api_key=config["data"].get("mp_api_key") or os.environ.get("MP_API_KEY"),
            properties=config["data"].get("mp_properties"),
            limit=config["data"].get("mp_limit", 50_000),
            cache_path=config["data"].get("mp_cache"),
            seed=seed,
        )
        if train_data.ndim == 1:
            train_data = train_data.reshape(-1, 1)
    else:
        sampler = get_system_sampler(system)
        data_kw = {"seed": seed}
        if system == "particle_in_box":
            data_kw["L"] = config["data"].get("box_L", 1.0)
            data_kw["n"] = 1
        elif system == "harmonic_oscillator":
            data_kw["x_min"] = config["data"].get("x_min", -5)
            data_kw["x_max"] = config["data"].get("x_max", 5)
            data_kw["omega"] = config["data"].get("ho_omega", 1.0)
            data_kw["n"] = config["data"].get("ho_n", 0)
        elif system in ("two_gaussians", "superposition"):
            data_kw["x_min"] = config["data"].get("x_min", -5)
            data_kw["x_max"] = config["data"].get("x_max", 5)
            data_kw["mu1"] = config["data"].get("gaussian_mu1", -1.0)
            data_kw["mu2"] = config["data"].get("gaussian_mu2", 1.0)
            data_kw["sigma"] = config["data"].get("gaussian_sigma", 0.5)
        train_data = sampler(n_samples, **data_kw)
        if train_data.ndim == 1:
            train_data = train_data.reshape(-1, 1)

    print("Train data shape:", train_data.shape)

    model_cfg = config["model"]
    input_dim = train_data.shape[1]
    if config["model"]["type"] == "realnvp":
        model = RealNVP(
            input_dim=input_dim,
            hidden_dim=model_cfg.get("hidden_dim", 64),
            num_blocks=model_cfg.get("num_blocks", 4),
            num_layers=model_cfg.get("num_layers", 2),
        )
    else:
        model = MAF(
            input_dim=input_dim,
            hidden_dim=model_cfg.get("hidden_dim", 64),
            num_blocks=model_cfg.get("num_blocks", 4),
        )

    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    trainer = Trainer(model, train_data, config, device=device)
    trainer.run()


if __name__ == "__main__":
    main()
