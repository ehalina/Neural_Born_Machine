"""
Каталог визуализаций: подключает общие библиотеки и перечисляет все варианты.
Запуск: python3 experiments/visualizations_catalog.py
"""
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import os
# Корень проекта
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def catalog():
    """Список всех визуализаций в проекте и используемые примитивы."""
    return [
        {
            "script": "experiments/visualize_1d.py",
            "name": "1D: плотность и сэмплы",
            "matplotlib": ["plt.subplots(1, 2)", "ax.plot", "ax.hist", "plt.savefig"],
            "описание": "Истинная P(x) vs обученная плотность; гистограммы истинных и сгенерированных сэмплов.",
        },
        {
            "script": "experiments/visualize_2d.py",
            "name": "2D: тепловая карта плотности",
            "matplotlib": ["plt.subplots(1, 2)", "ax.hist2d", "plt.savefig"],
            "описание": "Два 2D-гистограммы (hist2d): истинное и сгенерированное распределение, cmap=viridis.",
        },
        {
            "script": "experiments/visualize_neurons.py",
            "name": "Нейроны: веса и s(x), t(x)",
            "matplotlib": ["plt.subplots(n_rows, n_cols)", "ax.hist", "ax.plot", "plt.savefig"],
            "описание": "Гистограммы весов/bias по слоям; для 2D RealNVP — графики scale s(x) и shift t(x) по блокам.",
        },
        {
            "script": "experiments/visualize_architecture.py",
            "name": "Архитектура: граф модели",
            "matplotlib": ["plt.subplots", "FancyBboxPatch", "ax.annotate (стрелки)", "plt.savefig"],
            "patches": "mpatches / FancyBboxPatch — прямоугольники узлов; annotate — стрелки между узлами.",
            "описание": "Граф Input→Block0→…→Output; детализация одного блока (s_net, t_net и слои Linear/ReLU).",
        },
    ]


def show_available_apis():
    """Какие объекты дают импорты для визуализаций."""
    print("=== Подключённые библиотеки ===\n")
    print("sys:", sys.version.split()[0])
    print("torch:", torch.__version__)
    print("torch.nn:", "Linear, Sequential, Module, ...")
    print("numpy:", np.__version__)
    print("matplotlib.pyplot: plt.subplots, plt.savefig, plt.title, ...")
    # Что есть в mpatches для графов/фигур
    patch_examples = [x for x in dir(mpatches) if not x.startswith("_")][:15]
    print("matplotlib.patches (mpatches):", ", ".join(patch_examples))
    print()
    print("=== Используемые примитивы по скриптам ===\n")
    for v in catalog():
        print(f"  {v['name']}")
        print(f"    Скрипт: {v['script']}")
        print(f"    matplotlib: {', '.join(v['matplotlib'])}")
        if v.get("patches"):
            print(f"    patches: {v['patches']}")
        print(f"    {v['описание']}")
        print()


if __name__ == "__main__":
    show_available_apis()
