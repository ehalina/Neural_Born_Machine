"""
Визуализация «нейронов»: веса слоёв и преобразования потока (scale/shift в RealNVP).
Сохраняет гистограммы весов по слоям и графики s(x), t(x) по блокам.
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import RealNVP, MAF


def _get_weights_and_biases(module, prefix=""):
    """Собирает (name, weight_tensor, bias_tensor) для всех Linear."""
    out = []
    for name, child in module.named_children():
        full = f"{prefix}{name}" if prefix else name
        if isinstance(child, torch.nn.Linear):
            out.append((full, child.weight.detach().cpu().numpy(), child.bias.detach().cpu().numpy() if child.bias is not None else None))
        else:
            out.extend(_get_weights_and_biases(child, prefix=full + "."))
    return out


def plot_weight_histograms(ckpt_path: str, out_dir: str):
    """Гистограммы весов по слоям (и bias при наличии)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {})
    input_dim = model_cfg.get("input_dim", 1)
    model_type = model_cfg.get("type", "realnvp")
    if model_type == "maf":
        model = MAF(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4))
    else:
        model = RealNVP(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4), num_layers=model_cfg.get("num_layers", 2))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    items = _get_weights_and_biases(model)
    n_items = len(items)
    n_cols = 3
    n_rows = (n_items + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = np.atleast_2d(axes)
    for idx, (name, w, b) in enumerate(items):
        row, col = idx // n_cols, idx % n_cols
        ax = axes[row, col]
        ax.hist(w.flatten(), bins=50, alpha=0.8, label="weights", color="C0")
        if b is not None:
            ax.hist(b.flatten(), bins=30, alpha=0.6, label="bias", color="C1")
        ax.set_title(name[:40])
        ax.legend(fontsize=7)
    for idx in range(len(items), axes.size):
        row, col = idx // n_cols, idx % n_cols
        axes[row, col].set_visible(False)
    plt.tight_layout()
    path = os.path.join(out_dir, "weight_histograms.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("Saved", path)


def plot_flow_transforms_realnvp(ckpt_path: str, out_dir: str, x_min: float = -4.0, x_max: float = 4.0, n_pts: int = 300):
    """
    Для RealNVP с input_dim >= 2: по сетке (x, 0) или по первой координате строит s и t в каждом блоке.
    В 1D у RealNVP преобразуемая часть пустая (s/t не выводятся) — тогда скип.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {})
    if model_cfg.get("type") != "realnvp":
        print("Flow transforms only for RealNVP. Skip.")
        return
    dim = model_cfg.get("input_dim", 1)
    if dim < 2:
        print("RealNVP 1D: no scale/shift output to plot (transformed part is empty). Skip flow plot.")
        return
    model = RealNVP(
        input_dim=dim,
        hidden_dim=model_cfg.get("hidden_dim", 64),
        num_blocks=model_cfg.get("num_blocks", 4),
        num_layers=model_cfg.get("num_layers", 2),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Сетка: варьируем первую координату, остальные нули (или фиксированы)
    grid_1d = torch.linspace(x_min, x_max, n_pts)
    x = torch.zeros(n_pts, dim)
    x[:, 0] = grid_1d
    with torch.no_grad():
        n_blocks = len(model.blocks)
        fig, axes = plt.subplots(n_blocks, 2, figsize=(10, 3 * n_blocks))
        if n_blocks == 1:
            axes = axes.reshape(1, -1)
        for i, block in enumerate(model.blocks):
            x_a = (x * block.mask.to(x))
            s = block.s_net(x_a).numpy()  # (n_pts, dim-kept)
            t = block.t_net(x_a).numpy()
            for j in range(s.shape[1]):
                axes[i, 0].plot(grid_1d.numpy(), s[:, j], label=f"s_{j}")
                axes[i, 1].plot(grid_1d.numpy(), t[:, j], label=f"t_{j}")
            axes[i, 0].set_ylabel("s")
            axes[i, 0].legend(fontsize=7)
            axes[i, 0].set_title(f"Block {i+1}: scale")
            axes[i, 1].set_ylabel("t")
            axes[i, 1].legend(fontsize=7)
            axes[i, 1].set_title(f"Block {i+1}: shift")
        for j in range(2):
            axes[-1, j].set_xlabel("x (first dim)")
        plt.tight_layout()
        path = os.path.join(out_dir, "flow_scale_shift.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description="Visualize neuron weights and flow transforms")
    parser.add_argument("checkpoint", help="Path to .pt checkpoint")
    parser.add_argument("--out_dir", default="viz_neurons")
    parser.add_argument("--no_weights", action="store_true", help="Skip weight histograms")
    parser.add_argument("--no_flow", action="store_true", help="Skip flow s(x)/t(x) (RealNVP 1D only)")
    parser.add_argument("--x_min", type=float, default=-4.0)
    parser.add_argument("--x_max", type=float, default=4.0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.no_weights:
        plot_weight_histograms(args.checkpoint, args.out_dir)
    if not args.no_flow:
        plot_flow_transforms_realnvp(args.checkpoint, args.out_dir, args.x_min, args.x_max)


if __name__ == "__main__":
    main()
