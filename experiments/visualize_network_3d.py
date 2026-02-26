"""
3D визуализация сети: нейроны — точки, связи — цветные линии.
X = слой, Y = нейрон, Z = итерация обучения (снимок по эпохам).
"""
import argparse
import glob
import os
import re
import sys
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import RealNVP, MAF


def _get_layers_and_weights(module, prefix=""):
    """Список (in_f, out_f, weight_np) для каждого Linear по порядку."""
    out = []
    for name, child in module.named_children():
        full = f"{prefix}{name}" if prefix else name
        if isinstance(child, nn.Linear):
            w = child.weight.detach().cpu().numpy()
            out.append((child.in_features, child.out_features, w))
        else:
            out.extend(_get_layers_and_weights(child, prefix=full + "."))
    return out


def build_layer_sizes(model, input_dim):
    """Только размеры слоёв (без рёбер)."""
    items = _get_layers_and_weights(model)
    if not items:
        return [input_dim]
    layer_sizes = [input_dim]
    for in_f, out_f, w in items:
        if out_f == 0:
            continue
        layer_sizes.append(out_f)
    return layer_sizes


def build_edges(model, input_dim, layer_sizes, max_edges=400):
    """Рёбра (x0, y0_norm, x1, y1_norm, weight) для текущей модели."""
    items = _get_layers_and_weights(model)
    if not items:
        return []
    edges = []
    idx = 0
    for in_f, out_f, w in items:
        if out_f == 0:
            continue
        n0 = layer_sizes[idx]
        n1 = layer_sizes[idx + 1]
        x0, x1 = idx, idx + 1
        step_i = max(1, n0 // 15)
        step_j = max(1, n1 // 15)
        for ii in range(0, n0, step_i):
            for jj in range(0, n1, step_j):
                if ii < w.shape[0] and jj < w.shape[1]:
                    edges.append((x0, ii / max(n0 - 1, 1), x1, jj / max(n1 - 1, 1), float(w[ii, jj])))
        idx += 1
    if len(edges) > max_edges:
        idx = np.random.choice(len(edges), max_edges, replace=False)
        edges = [edges[i] for i in idx]
    return edges


def _load_model(ckpt_path, model_cfg, input_dim, model_type):
    if model_type == "maf":
        model = MAF(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64),
                   num_blocks=model_cfg.get("num_blocks", 4))
    else:
        model = RealNVP(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64),
                        num_blocks=model_cfg.get("num_blocks", 4), num_layers=model_cfg.get("num_layers", 2))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _collect_checkpoints(run_dir):
    """Чекпоинты ckpt_epoch_*.pt по возрастанию эпохи."""
    pattern = os.path.join(run_dir, "ckpt_epoch_*.pt")
    paths = glob.glob(pattern)
    def epoch_num(p):
        m = re.search(r"ckpt_epoch_(\d+)\.pt", os.path.basename(p))
        return int(m.group(1)) if m else 0
    return sorted(paths, key=epoch_num)


def plot_network_3d(ckpt_paths, out_path: str, max_edges=400, point_size=28, figsize=(14, 10)):
    """Z = итерация обучения: каждый чекпоинт — один уровень по Z."""
    if not ckpt_paths:
        raise ValueError("Need at least one checkpoint")
    ckpt0 = torch.load(ckpt_paths[0], map_location="cpu", weights_only=False)
    model_cfg = ckpt0.get("config", {}).get("model", {})
    input_dim = model_cfg.get("input_dim", 1)
    model_type = model_cfg.get("type", "realnvp")
    model0 = _load_model(ckpt_paths[0], model_cfg, input_dim, model_type)
    layer_sizes = build_layer_sizes(model0, input_dim)
    n_iterations = len(ckpt_paths)

    fig = plt.figure(figsize=figsize)
    fig.patch.set_facecolor("#0d1117")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0d1117")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#30363d")
    ax.yaxis.pane.set_edgecolor("#30363d")
    ax.zaxis.pane.set_edgecolor("#30363d")
    ax.tick_params(colors="#8b949e")
    ax.xaxis.label.set_color("#c9d1d9")
    ax.yaxis.label.set_color("#c9d1d9")
    ax.zaxis.label.set_color("#c9d1d9")

    cmap_layer = cm.get_cmap("plasma")
    all_weights = []

    for z_iter, ckpt_path in enumerate(ckpt_paths):
        model = _load_model(ckpt_path, model_cfg, input_dim, model_type)
        edges = build_edges(model, input_dim, layer_sizes, max_edges=max_edges)
        all_weights.extend([e[4] for e in edges])

        # Нейроны на этой итерации (Z = z_iter)
        for x, n in enumerate(layer_sizes):
            n_show = min(n, 30)
            for i in range(n_show):
                y = i / max(n_show - 1, 1)
                layer_idx = x
                color = cmap_layer(0.2 + 0.6 * layer_idx / max(len(layer_sizes) - 1, 1))
                ax.scatter([x], [y], [z_iter], c=[color], s=point_size, alpha=0.9, edgecolors="none")

        # Связи на этой итерации (в плоскости Z = z_iter)
        if not edges:
            continue
        w_min, w_max = min(e[4] for e in edges), max(e[4] for e in edges)
        if w_max <= w_min:
            w_max = w_min + 1
        for (x0, y0, x1, y1, w) in edges:
            t = (w - w_min) / (w_max - w_min)
            r = max(0, min(1, t))
            b = max(0, min(1, 1 - t))
            g = 0.25 + 0.5 * (1 - abs(t - 0.5) * 2)
            ax.plot([x0, x1], [y0, y1], [z_iter, z_iter], color=(r, g, b, 0.35), linewidth=0.7)

    ax.set_xlabel("Layer")
    ax.set_ylabel("Neuron")
    ax.set_zlabel("Training iteration (epoch)")
    ax.set_xlim(-0.2, len(layer_sizes) - 1 + 0.2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_zlim(-0.2, n_iterations - 1 + 0.2)
    ax.set_title("Network 3D  —  Z = training step", color="#c9d1d9", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#0d1117", edgecolor="none")
    plt.close()
    print("Saved", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="*", help="One or more .pt, or use --run_dir")
    parser.add_argument("--run_dir", default=None, help="e.g. runs/exp1 — подхватит все ckpt_epoch_*.pt")
    parser.add_argument("--out", default="viz_neurons/network_3d.png")
    parser.add_argument("--max_edges", type=int, default=400)
    parser.add_argument("--point_size", type=int, default=28)
    args = parser.parse_args()

    if args.run_dir:
        ckpt_paths = _collect_checkpoints(args.run_dir)
        if not ckpt_paths:
            print("No ckpt_epoch_*.pt in", args.run_dir)
            return
        print("Using", len(ckpt_paths), "checkpoints:", [os.path.basename(p) for p in ckpt_paths])
    elif args.checkpoint:
        ckpt_paths = args.checkpoint
    else:
        print("Give checkpoint(s) or --run_dir runs/exp1")
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plot_network_3d(ckpt_paths, args.out, max_edges=args.max_edges, point_size=args.point_size)


if __name__ == "__main__":
    main()
