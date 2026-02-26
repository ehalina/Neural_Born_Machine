#!/usr/bin/env python3
"""
Чат с моделью (Flask): загрузка чекпоинта, генерация, log_prob, графики.
Запуск: python3 app_chat_flask.py  →  открой http://127.0.0.1:5000
"""
import os
import re
import tempfile
import base64
import io
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in __import__("sys").path:
    __import__("sys").path.insert(0, APP_DIR)
os.chdir(APP_DIR)
from models import RealNVP, MAF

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
            model = MAF(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4))
        else:
            model = RealNVP(input_dim=input_dim, hidden_dim=model_cfg.get("hidden_dim", 64), num_blocks=model_cfg.get("num_blocks", 4), num_layers=model_cfg.get("num_layers", 2))
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        STATE["model"] = model
        STATE["ckpt_path"] = path
        STATE["input_dim"] = input_dim
        STATE["config"] = cfg
        return f"Модель загружена: {path}<br>Размерность: {input_dim}, тип: {model_type}"
    except Exception as e:
        return f"Ошибка: {e}"


def sample(n: int) -> str:
    if STATE["model"] is None:
        return "Сначала загрузи модель: напиши «загрузи runs/exp1/ckpt_epoch_10.pt»"
    n = max(1, min(n, 100_000))
    with torch.no_grad():
        x = STATE["model"].sample(n).numpy()
    x_flat = x.flatten()
    s = f"Сгенерировано {n} сэмплов, shape: {x.shape}<br>mean ≈ {x_flat.mean():.4f}, std ≈ {x_flat.std():.4f}<br>"
    s += f"Первые 10: {x_flat[:10].tolist()}"
    return s


def log_prob_at(point_str: str) -> str:
    if STATE["model"] is None:
        return "Сначала загрузи модель."
    try:
        parts = [float(p.strip()) for p in re.split(r"[\s,;]+", point_str) if p.strip()]
    except ValueError:
        return "Введи числа через пробел или запятую."
    dim = STATE["input_dim"]
    if len(parts) != dim:
        return f"Нужно {dim} число(ел), получено {len(parts)}."
    x = torch.tensor([parts], dtype=torch.float32)
    with torch.no_grad():
        lp = STATE["model"].log_prob(x).item()
    return f"log P(x) = {lp:.4f}  в точке x = {parts}"


def plot_distribution() -> tuple:
    """Возвращает (text, base64_image или None)."""
    if STATE["model"] is None:
        return "Сначала загрузи модель.", None
    dim = STATE["input_dim"]
    if dim == 1:
        with torch.no_grad():
            x = STATE["model"].sample(10_000).numpy().squeeze()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(x, bins=80, density=True, color="steelblue", alpha=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("Density")
        ax.set_title("Learned distribution (10k samples)")
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120)
        plt.close()
        buf.seek(0)
        return "Распределение (10k сэмплов):", base64.b64encode(buf.read()).decode()
    if dim == 2:
        with torch.no_grad():
            x = STATE["model"].sample(5000).numpy()
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist2d(x[:, 0], x[:, 1], bins=50, cmap="viridis")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=120)
        plt.close()
        buf.seek(0)
        return "Распределение (5k сэмплов):", base64.b64encode(buf.read()).decode()
    return f"График только для 1D/2D, у модели dim={dim}.", None


def handle_message(msg: str) -> tuple:
    """(reply_text, image_base64 или None)"""
    msg = msg.strip()
    if not msg:
        return "Напиши команду или «помощь».", None
    m = msg.lower()
    # Загрузка
    if "загруз" in m or m.startswith("load "):
        path = re.sub(r"(?:загрузи|load)\s+", "", msg, flags=re.I).strip()
        return load_model(path), None
    if "помощ" in m or m == "help":
        return """<b>Команды:</b><br>
• Загрузить: <tt>загрузи runs/exp1/ckpt_epoch_10.pt</tt><br>
• Сгенерировать: <tt>сгенерируй 500</tt> или <tt>generate 1000</tt><br>
• log P(x): <tt>log prob 0.5</tt> (1D) или <tt>log prob -1 0.3</tt> (2D)<br>
• График: <tt>нарисуй распределение</tt> или <tt>plot</tt>""", None
    if "сгенерируй" in m or "generate" in m or "sample" in m:
        match = re.search(r"(\d+)", msg)
        n = int(match.group(1)) if match else 1000
        return sample(n), None
    if "log prob" in m or "log_prob" in m or "вероятность" in m:
        rest = re.sub(r"log\s*prob|log_prob|вероятность в?", "", msg, flags=re.I).strip()
        return log_prob_at(rest), None
    if "нарисуй" in m or "plot" in m or "график" in m or "распредел" in m:
        return plot_distribution()
    return "Не поняла. Напиши «помощь».", None


# Flask app
def create_app():
    from flask import Flask, request, jsonify, send_from_directory
    app = Flask(__name__)

    @app.route("/")
    def index():
        return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Чат с моделью</title>
<style>
  body { font-family: system-ui; max-width: 700px; margin: 2rem auto; padding: 0 1rem; }
  #log { border: 1px solid #ccc; padding: 1rem; min-height: 200px; max-height: 50vh; overflow-y: auto; margin-bottom: 1rem; }
  .user { color: #06c; margin: 0.5rem 0; }
  .bot { color: #363; margin: 0.5rem 0; white-space: pre-wrap; }
  input[type=text] { width: 100%; padding: 0.5rem; font-size: 1rem; }
  button { padding: 0.5rem 1rem; margin-top: 0.5rem; }
  img { max-width: 100%; height: auto; margin-top: 0.5rem; }
</style></head><body>
  <h1>Чат с моделью</h1>
  <p>Загрузи чекпоинт, затем проси сгенерировать сэмплы, log prob или график.</p>
  <div id="log"></div>
  <form id="f">
    <input type="text" name="msg" placeholder="Например: загрузи runs/exp1/ckpt_epoch_10.pt" autocomplete="off">
    <button type="submit">Отправить</button>
  </form>
  <script>
    const log = document.getElementById('log');
    const f = document.getElementById('f');
    function add(user, bot, img) {
      const d = document.createElement('div');
      d.innerHTML = '<div class="user">' + (user ? 'Вы: ' + user : '') + '</div><div class="bot">' + (bot || '') + '</div>' + (img ? '<img src="data:image/png;base64,' + img + '" alt="plot">' : '');
      log.appendChild(d);
      log.scrollTop = log.scrollHeight;
    }
    f.onsubmit = function(e) {
      e.preventDefault();
      const msg = f.msg.value.trim();
      if (!msg) return;
      add(msg, null, null);
      f.msg.value = '';
      fetch('/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ msg: msg }) })
        .then(r => r.json())
        .then(d => { add(null, d.reply, d.image || null); });
    };
  </script>
</body></html>"""

    @app.route("/chat", methods=["POST"])
    def chat():
        data = request.get_json() or {}
        msg = data.get("msg", "").strip()
        reply, image_b64 = handle_message(msg)
        return jsonify({"reply": reply, "image": image_b64})

    return app


if __name__ == "__main__":
    try:
        from flask import Flask
    except ImportError:
        print("Установи Flask: python3 -m pip install --user flask")
        exit(1)
    app = create_app()
    print("Открой в браузере: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
