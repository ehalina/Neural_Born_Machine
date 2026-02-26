# Neural Born Machine

**Репозиторий:** [github.com/ehalina/Neural_Born_Machine](https://github.com/ehalina/Neural_Born_Machine)

Это **не языковая модель** (не как GPT): она работает с **числами и векторами**, а не с текстом. Модель учится на примерах чисел (или векторов) и потом умеет: **генерировать новые похожие примеры** и **говорить, насколько «типична» любая точка**. Всё пошагово ниже — от установки до игры с моделью в чате.

---

## Что нужно

- Компьютер с **Python 3** (проверка: в терминале набери `python3 --version`).
- Терминал (на Mac — «Терминал», в VS Code — встроенный терминал).

---

## Шаг 1. Открыть папку проекта и поставить зависимости

В терминале перейди в папку проекта и установи библиотеки:

```bash
cd "/Users/gala/Documents/Neural Born Machine"
python3 -m pip install -r requirements.txt
```

**Что происходит:** `pip` ставит PyTorch, numpy, matplotlib, Flask и др. — всё, что нужно для обучения и чата. Один раз достаточно.

---

## Шаг 2. Обучить модель

Запусти обучение на простом примере — распределение «два гауссиана» (две горки):

```bash
python3 run_train.py --system two_gaussians --model realnvp --n_samples 100000 --run_name exp1
```

**Что происходит:**

- Генерируются 100 000 точек из выбранного распределения (только числа, без формул).
- Нейросеть (нормализующий поток) учится подстраивать своё распределение под эти точки.
- Каждые 10 эпох в папку `runs/exp1/` сохраняются чекпоинты (`ckpt_epoch_10.pt`, `ckpt_epoch_20.pt`, …). Это и есть «модель».

Обучение может занять несколько минут. В конце в `runs/exp1/` будет лежать, например, `ckpt_epoch_100.pt` — его и будем подгружать в чат.

---

## Шаг 3. Поиграться с моделью в чате

Запусти веб-чат:

```bash
python3 app_chat_flask.py
```

В терминале появится строка вида: **Открой в браузере: http://127.0.0.1:5000**. Открой эту ссылку в браузере.

**В чате по шагам:**

1. Напиши: **загрузи runs/exp1/ckpt_epoch_100.pt**  
   Модель подгрузится в память (ответ что-то вроде «Модель загружена»).

2. Напиши: **сгенерируй 500**  
   Модель сгенерирует 500 новых точек «как из тех же данных» — в ответе будут форма, среднее, первые значения.

3. Напиши: **нарисуй распределение**  
   Появится картинка — гистограмма того, как модель «видит» распределение.

4. Напиши: **log prob 0.5**  
   Модель скажет, насколько типична точка 0.5 (одно число — логарифм вероятности).

Чтобы остановить чат — в терминале нажми `Ctrl+C`.

---

## Кратко: что делает каждый шаг

| Шаг | Команда | Зачем |
|-----|--------|--------|
| 1 | `pip install -r requirements.txt` | Ставит всё необходимое (PyTorch, Flask и т.д.). |
| 2 | `python3 run_train.py --system two_gaussians ...` | Обучает модель на 100k точек и сохраняет чекпоинты в `runs/exp1/`. |
| 3 | `python3 app_chat_flask.py` | Поднимает локальный сайт-чат; в браузере загружаешь модель и просишь сгенерировать точки или нарисовать распределение. |

---

## Ещё варианты

- **Другие распределения:** вместо `two_gaussians` можно указать `harmonic_oscillator`, `particle_in_box` (см. раздел Systems ниже).
- **Оценка модели:**  
  `python3 run_eval.py runs/exp1/ckpt_epoch_100.pt --out report.json` — посчитает метрики и сохранит в `report.json`.
- **Картинки:**  
  `python3 experiments/visualize_1d.py runs/exp1/ckpt_epoch_100.pt --out plot_1d.png` — сохранит график сравнения истинного и обученного распределения.

Подробнее по шагам обучения и визуализациям — в [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

---

## Структура проекта

```
/data          — генерация данных (игрушечные распределения, при желании Materials Project)
/models        — архитектуры (RealNVP, MAF)
/training      — цикл обучения, чекпоинты, TensorBoard
/evaluation    — метрики (KL, Wasserstein, MMD и др.)
/experiments   — скрипты визуализации (1D, 2D, нейроны, 3D-граф)
config/        — настройки (default.yaml, materials_project.yaml)
runs/          — папки с чекпоинтами по имени эксперимента (exp1, …)
```

---

## Systems (откуда брать данные для обучения)

- **two_gaussians** — суперпозиция двух гауссианов (интерференция).
- **harmonic_oscillator** — основное состояние гармонического осциллятора.
- **particle_in_box** — частица в ящике.
- **materials_project** — данные Materials Project (свойства материалов); нужен API key, см. [config/materials_project.yaml](config/materials_project.yaml) и [materialsproject.org/api](https://materialsproject.org/api).

---

## Конфиг

Параметры по умолчанию — в `config/default.yaml`. Через аргументы можно переопределять: `--system`, `--model`, `--n_samples`, `--run_name`, `--seed`. Для Materials Project используется `config/materials_project.yaml` и переменная окружения `MP_API_KEY`.

---

## Репозиторий и GitHub

Код проекта: **[https://github.com/ehalina/Neural_Born_Machine](https://github.com/ehalina/Neural_Born_Machine)**.

Чтобы отправить эту папку в этот репозиторий (он сейчас пустой), выполни в терминале из папки проекта:

```bash
cd "/Users/gala/Documents/Neural Born Machine"
git init
git remote add origin https://github.com/ehalina/Neural_Born_Machine.git
git add .
git commit -m "Neural Born Machine: generative model of Born distribution"
git branch -M main
git push -u origin main
```

(Потребуется авторизация в GitHub — токен или SSH.)

---

## Теоретическая заметка

Модель учит **распределение вероятностей** по сэмплам (классическую «тень» квантового правила Борна P(x)=|ψ(x)|²), без восстановления волновой функции и фазы. Подробнее — в [DISCUSSION.md](DISCUSSION.md).
