"""
Generate and save Born distribution datasets (samples only).
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import get_system_sampler, list_systems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", default="two_gaussians", choices=list_systems())
    parser.add_argument("--n_samples", type=int, default=100_000)
    parser.add_argument("--out_dir", default="data/generated")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sampler = get_system_sampler(args.system)
    kw = {"seed": args.seed, "x_min": -5, "x_max": 5}
    if args.system == "particle_in_box":
        kw = {"seed": args.seed, "L": 1.0, "n": 1}
    elif args.system == "harmonic_oscillator":
        kw = {"seed": args.seed, "x_min": -5, "x_max": 5, "omega": 1.0, "n": 0}
    elif args.system in ("two_gaussians", "superposition"):
        kw = {"seed": args.seed, "x_min": -5, "x_max": 5, "mu1": -1.0, "mu2": 1.0, "sigma": 0.5}
    elif args.system == "two_particle_2d":
        kw = {"seed": args.seed}

    data = sampler(args.n_samples, **kw)
    path = os.path.join(args.out_dir, f"{args.system}_n{args.n_samples}.npy")
    np.save(path, data)
    print("Saved", path, "shape", data.shape)


if __name__ == "__main__":
    main()
