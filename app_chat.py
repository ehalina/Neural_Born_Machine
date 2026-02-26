#!/usr/bin/env python3
"""
Чат с моделью: загрузка чекпоинта, генерация сэмплов, log_prob, графики.
Запуск: python3 app_chat.py
Открой в браузере указанный URL (например http://127.0.0.1:7860).
"""
import os
import sys
import re
import tempfile
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import RealNVP, MAF


# Глобальное состояние: текущая модель и конфиг
STATE = {"model": None, "ckpt_path": None, "input_dim": 1, "config": {}}


def load_model(path: str) -> str:
    path = path.strip()
    if not path or not os.path.isfile(path):
        return f"Файл не найден: {path}"
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model_cfg = cfg.get("model", {})
        input_dim = model_cfg.get("input_dim", 1)
        model_type = model_cfg.get("type", "realnvp")
        if model_type == "maf":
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
        STATE["model"] = model
        STATE["ckpt_path"] = path
        STATE["input_dim"] = input_dim
        STATE["config"] = cfg
        return f"Модель загружена: {path}\nРазмерность входа: {input_dim}, тип: {model_type}"
    except Exception as e:
        return f"Ошибка загрузки: {e}"


def sample(n: int) -> str:
    if STATE["model"] is None:
        return "Сначала загрузи модель: напиши «загрузи runs/exp1/ckpt_epoch_10.pt»"
    n = max(1, min(n, 100_000))
    with torch.no_grad():
        x = STATE["model"].sample(n).numpy()
    x_flat = x.flatten()
    mean = x_flat.mean()
    std = x_flat.std()
    s = f"Сгенерировано {n} сэмплов. shape: {x.shape}\n"
    s += f"mean ≈ {mean:.4f}, std ≈ {std:.4f}\n"
    if x.size <= 20:
        s += f"Значения: {x.flatten().tolist()}"
    else:
        s += f"Первые 10: {x_flat[:10].tolist()}"
    return s


def log_prob_at(point_str: str) -> str:
    if STATE["model"] is None:
        return "Сначала загрузи модель."
    try:
        parts = [float(p.strip()) for p in re.split(r"[\s,;]+", point_str) if p.strip()]
    except ValueError:
        return "Введи числа через пробел или запятую, например: 0.5 или -1, 0, 0.3"
    dim = STATE["input_dim"]
    if len(parts) != dim:
        return f"Ожидается {dim} число(ел), получено {len(parts)}. Пример: {' '.join(['0.0'] * dim)}"
    x = torch.tensor([parts], dtype=torch.float32)
    with torch.no_grad():
        lp = STATE["model"].log_prob(x).item()
    return f"log P(x) = {lp:.4f}  (в точке x = {parts})"


def plot_distribution() -> str:
    if STATE["model"] is None:
        return "Сначала загрузи модель."
    dim = STATE["input_dim"]
    if dim == 1:
        with torch.no_grad():
            x = STATE["model"].sample(10_000).numpy().squeeze()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(x, bins=80, density=True, color="steelblue", alpha=0.8, edgecolor="white")
        ax.set_xlabel("x")
        ax.set_ylabel("Density")
        ax.set_title("Learned distribution (10k samples)")
        plt.tight_layout()
        path = os.path.join(tempfile.gettempdir(), "nbm_chat_plot.png")
        plt.savefig(path, dpi=120)
        plt.close()
        return path
    if dim == 2:
        with torch.no_grad():
            x = STATE["model"].sample(5000).numpy()
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist2d(x[:, 0], x[:, 1], bins=50, cmap="viridis")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_title("Learned distribution (5k samples)")
        plt.tight_layout()
        path = os.path.join(tempfile.gettempdir(), "nbm_chat_plot.png")
        plt.savefig(path, dpi=120)
        plt.close()
        return path
    return f"График только для 1D или 2D, у модели dim={dim}. Используй «сгенерируй 1000» и посмотри статистику."


HELP_TEXT = """
**Команды (можно писать по-русски или по-английски):**

• **Загрузить модель:**  
  «загрузи runs/exp1/ckpt_epoch_10.pt» / load runs/exp1/ckpt_epoch_10.pt

• **Сгенерировать сэмплы:**  
  «сгенерируй 500» / generate 500 / sample 1000

• **Логарифм вероятности в точке:**  
  «log prob 0.5» или «вероятность в 0.5» (для 1D)  
  «log prob -1 0.3» (для 2D — два числа через пробел)

• **График распределения:**  
  «нарисуй распределение» / plot / график

• **Помощь:**  
  помощь / help
"""


def chat(message: str, history: list) -> tuple:
    msg = message.strip().lower()
    reply = ""
    image_path = None

    if not msg:
        return history, image_path, "Напиши команду или «помощь»."

    # Загрузка
    if "загруз" in msg or msg.startswith("load "):
        m = re.search(r"(?:загрузи|load)\s+(.+)", message, re.I)
        path = m.group(1).strip() if m else msg.replace("load", "").strip()
        reply = load_model(path)
    # Помощь
    elif "помощ" in msg or msg == "help":
        reply = HELP_TEXT
    # Сэмплы
    elif "сгенерируй" in msg or "generate" in msg or "sample" in msg or "выдай" in msg:
        m = re.search(r"(\d+)", message)
        n = int(m.group(1)) if m else 1000
        reply = sample(n)
    # log prob
    elif "log prob" in msg or "вероятность в" in msg or "log_prob" in msg:
        rest = message
        for prefix in ["log prob", "log_prob", "вероятность в"]:
            if prefix in rest.lower():
                rest = rest.lower().split(prefix, 1)[-1].strip()
                break
        reply = log_prob_at(rest)
    # График
    elif "нарисуй" in msg or "plot" in msg or "график" in msg or "распредел" in msg:
        out = plot_distribution()
        if out.endswith(".png") and os.path.isfile(out):
            image_path = out
            reply = "Вот распределение (сгенерированные сэмплы):"
        else:
            reply = out
    else:
        reply = "Не поняла. Напиши «помощь» для списка команд."

    history = history + [(message, reply)]
    return history, image_path, ""


def run():
    try:
        import gradio as gr
    except ImportError:
        import sys
        py = sys.executable or "python3"
        print("Gradio не найден. Установи для текущего Python:")
        print(f"  {py} -m pip install --user gradio")
        print("Затем снова запусти:")
        print(f"  {py} app_chat.py")
        return
    with gr.Blocks(title="Neural Born Machine — чат с моделью", theme=gr.themes.Soft()) as demo:
        gr.Markdown("## Чат с моделью\nЗагрузи чекпоинт и проси сгенерировать сэмплы, log_prob или график.")
        chatbot = gr.Chatbot(label="Диалог", height=400)
        img = gr.Image(label="График", height=300)
        msg_in = gr.Textbox(placeholder="Например: загрузи runs/exp1/ckpt_epoch_10.pt", label="Сообщение")
        submit_btn = gr.Button("Отправить")

        def respond(message, history):
            history, image_path, _ = chat(message, history)
            return history, image_path if image_path else None

        submit_btn.click(respond, [msg_in, chatbot], [chatbot, img])
        msg_in.submit(respond, [msg_in, chatbot], [chatbot, img])
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    run()
