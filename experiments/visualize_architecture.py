"""
Визуализация архитектуры модели в виде графа: слои — узлы, связи — стрелки.
Сохраняет PNG и при наличии graphviz — красивый иерархический граф.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def _collect_nodes_edges(module, prefix="", parent_id=None, nodes=None, edges=None, layer_counter=None):
    """Рекурсивно обходит модель, собирает узлы и рёбра. Возвращает (nodes, edges)."""
    if nodes is None:
        nodes = []
    if edges is None:
        edges = []
    if layer_counter is None:
        layer_counter = [0]

    my_id = f"{prefix}_{layer_counter[0]}" if prefix else "input"
    layer_counter[0] += 1

    if parent_id is not None:
        edges.append((parent_id, my_id))

    if isinstance(module, nn.Sequential):
        prev = my_id
        for i, child in enumerate(module):
            child_id = f"{my_id}_L{i}"
            name = child.__class__.__name__
            if isinstance(child, nn.Linear):
                name += f"\n{child.in_features}→{child.out_features}"
            nodes.append((child_id, name, "layer"))
            edges.append((prev, child_id))
            prev = child_id
            if isinstance(child, nn.Module) and not isinstance(child, (nn.Linear, nn.ReLU, nn.Tanh)):
                _collect_nodes_edges(child, child_id, child_id, nodes, edges, layer_counter)
        return nodes, edges

    if isinstance(module, nn.ModuleList):
        for i, child in enumerate(module):
            block_id = f"block_{i}"
            nodes.append((block_id, f"Block {i}", "block"))
            edges.append((my_id if my_id != "input" else parent_id, block_id))
            _collect_nodes_edges(child, block_id, block_id, nodes, edges, layer_counter)
        return nodes, edges

    # Один модуль (CouplingBlock и т.д.)
    for name, child in module.named_children():
        if isinstance(child, (nn.Linear, nn.ReLU, nn.Tanh)):
            continue
        child_id = f"{my_id}_{name}"
        label = child.__class__.__name__
        if hasattr(child, "dim"):
            label += f" (dim={child.dim})"
        nodes.append((child_id, label, "module"))
        edges.append((my_id, child_id))
        _collect_nodes_edges(child, child_id, child_id, nodes, edges, layer_counter)
    return nodes, edges


def _build_graph_from_model(model):
    """Строит узлы и рёбра: верхний уровень Input -> Block_i -> Output и детализация одного блока."""
    nodes = [("input", "Input", "io")]
    edges = []
    if hasattr(model, "blocks"):
        n_blocks = len(model.blocks)
        for i in range(n_blocks):
            block_id = f"block_{i}"
            nodes.append((block_id, f"Coupling {i}", "block"))
            edges.append(("input" if i == 0 else f"block_{i-1}", block_id))
        edges.append((f"block_{n_blocks-1}", "output"))
    nodes.append(("output", "Output", "io"))
    return nodes, edges


def _build_detailed_block(block, block_idx):
    """Один CouplingBlock: s_net и t_net как цепочки слоёв."""
    nodes, edges = [], []
    for subname in ("s_net", "t_net"):
        sub = getattr(block, subname, None)
        if sub is None:
            continue
        sub_id = f"b{block_idx}_{subname}"
        nodes.append((sub_id, subname, "sub"))
        prev = sub_id
        for j, layer in enumerate(sub):
            lid = f"{sub_id}_{j}"
            if isinstance(layer, nn.Linear):
                nodes.append((lid, f"Linear\n{layer.in_features}→{layer.out_features}", "layer"))
            else:
                nodes.append((lid, layer.__class__.__name__, "layer"))
            edges.append((prev, lid))
            prev = lid
    return nodes, edges


def draw_graph_matplotlib(nodes, edges, out_path, title="Model architecture", model=None):
    """Рисует граф: верхний уровень + детализация первого блока."""
    pos = {}
    # Верхний уровень: input — block_0 — block_1 — ... — output
    n_main = len([n for n in nodes if n[2] in ("io", "block")])
    for i, (nid, _, kind) in enumerate(nodes):
        if kind == "io":
            pos[nid] = (0 if nid == "input" else (n_main - 1) * 2.2, 0)
        elif kind == "block":
            idx = int(nid.split("_")[1])
            pos[nid] = (1 + idx * 2.2, 0)

    fig, ax = plt.subplots(1, 1, figsize=(max(10, (n_main - 1) * 2), 5))
    ax.set_aspect("equal")
    ax.axis("off")

    for nid, label, kind in nodes:
        x, y = pos[nid]
        if kind == "io":
            color = "#2E7D32" if nid == "input" else "#1565C0"
            box = FancyBboxPatch((x - 0.5, y - 0.35), 1.0, 0.7, boxstyle="round,pad=0.08",
                                facecolor=color, edgecolor="white", linewidth=2, alpha=0.95)
            ax.add_patch(box)
            ax.text(x, y, label, ha="center", va="center", fontsize=12, color="white", weight="bold")
        elif kind == "block":
            box = FancyBboxPatch((x - 0.55, y - 0.4), 1.1, 0.8, boxstyle="round,pad=0.08",
                                facecolor="#FFB74D", edgecolor="#E65100", linewidth=1.5, alpha=0.95)
            ax.add_patch(box)
            ax.text(x, y, label, ha="center", va="center", fontsize=11, weight="bold")

    for a, b in edges:
        if a not in pos or b not in pos:
            continue
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        dx = x1 - x0
        ax.annotate("", xy=(x1 - 0.5, y1), xytext=(x0 + 0.5, y0),
                    arrowprops=dict(arrowstyle="->", color="#424242", lw=2.5))
    ax.set_xlim(-1.2, (n_main - 1) * 2.2 + 1.5)
    ax.set_ylim(-1, 1)
    ax.set_title(title, fontsize=14, weight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved", out_path)


def draw_block_detail_matplotlib(model, out_path, block_idx=0):
    """Детальный граф одного блока: s_net и t_net как цепочки."""
    if not hasattr(model, "blocks") or block_idx >= len(model.blocks):
        return
    block = model.blocks[block_idx]
    nodes, edges = _build_detailed_block(block, block_idx)
    pos = {}
    y_s, y_t = 0.8, -0.8
    for nid, label, kind in nodes:
        if "s_net" in nid:
            if nid.endswith("s_net"):
                pos[nid] = (0, y_s)
            else:
                j = int(nid.split("_")[-1])
                pos[nid] = (1 + j * 1.3, y_s)
        elif "t_net" in nid:
            if nid.endswith("t_net"):
                pos[nid] = (0, y_t)
            else:
                j = int(nid.split("_")[-1])
                pos[nid] = (1 + j * 1.3, y_t)
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.set_aspect("equal")
    ax.axis("off")
    for nid, label, kind in nodes:
        x, y = pos[nid]
        if kind == "sub":
            box = FancyBboxPatch((x - 0.4, y - 0.25), 0.8, 0.5, boxstyle="round,pad=0.05",
                                facecolor="#B3E5FC", edgecolor="#0277BD", linewidth=1.2)
        else:
            box = FancyBboxPatch((x - 0.35, y - 0.2), 0.7, 0.4, boxstyle="round,pad=0.03",
                                facecolor="#E1F5FE", edgecolor="#01579B", linewidth=1)
        ax.add_patch(box)
        ax.text(x, y, label.replace("→", "→"), ha="center", va="center", fontsize=8)
    for a, b in edges:
        x0, y0 = pos[a]
        x1, y1 = pos[b]
        ax.annotate("", xy=(x1 - 0.35, y1), xytext=(x0 + 0.4, y0),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
    ax.set_xlim(-0.8, max(p[0] for p in pos.values()) + 0.8)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title(f"Coupling block {block_idx} (s_net & t_net)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved", out_path)


def draw_graph_graphviz(model, out_path, title="Model architecture"):
    """Рисует граф через graphviz (если установлен)."""
    try:
        import graphviz
    except ImportError:
        return False
    nodes, edges = _build_graph_from_model(model)
    dot = graphviz.Digraph(comment=title)
    dot.attr(rankdir="LR", splines="ortho", nodesep="0.5", ranksep="0.8")
    dot.attr("node", shape="box", style="rounded,filled", fontname="Helvetica", fontsize="11")
    for nid, label, kind in nodes:
        if kind == "io":
            dot.node(nid, label, fillcolor="#2E7D32" if nid == "input" else "#1565C0")
        elif kind == "block":
            dot.node(nid, label, fillcolor="#FFB74D")
    for a, b in edges:
        dot.edge(a, b)
    dot.render(out_path.replace(".png", ""), format="png", cleanup=True)
    print("Saved", out_path.replace(".png", "") + ".png")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to .pt checkpoint")
    parser.add_argument("--out", default=None, help="Output path (default: viz_neurons/architecture.png)")
    parser.add_argument("--out_dir", default="viz_neurons")
    parser.add_argument("--format", choices=["matplotlib", "graphviz", "both"], default="both")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    model_cfg = config.get("model", {})
    input_dim = model_cfg.get("input_dim", 1)
    model_type = model_cfg.get("type", "realnvp")

    if model_type == "maf":
        from models import MAF
        model = MAF(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64),
                    num_blocks=model_cfg.get("num_blocks", 4))
    else:
        from models import RealNVP
        model = RealNVP(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64),
                        num_blocks=model_cfg.get("num_blocks", 4), num_layers=model_cfg.get("num_layers", 2))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    nodes, edges = _build_graph_from_model(model)
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = args.out or os.path.join(out_dir, "architecture.png")
    title = f"{model_type.upper()} (dim={input_dim})"

    if args.format in ("matplotlib", "both"):
        draw_graph_matplotlib(nodes, edges, out_path, title=title, model=model)
        draw_block_detail_matplotlib(model, os.path.join(out_dir, "architecture_block0_detail.png"), block_idx=0)

    if args.format in ("graphviz", "both"):
        png_path = os.path.join(out_dir, "architecture_graphviz.png")
        if not draw_graph_graphviz(model, png_path, title=title):
            print("Graphviz: pip install graphviz + brew install graphviz")


if __name__ == "__main__":
    main()
