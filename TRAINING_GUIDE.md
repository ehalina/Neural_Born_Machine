# Пошаговая инструкция: обучение и визуализация

## Шаг 0. Окружение

```bash
cd "Neural Born Machine"
pip install -r requirements.txt
```

**Что происходит:** ставятся PyTorch, numpy, scipy, matplotlib, tensorboard, pyyaml, tqdm.

---

## Шаг 1. Запуск обучения

```bash
python3 run_train.py --system two_gaussians --model realnvp --n_samples 100000 --run_name exp1
```

(На macOS часто нет команды `python`, используйте `python3`.)

**Что происходит по шагам:**

1. **Загрузка конфига** — из `config/default.yaml` (плюс переопределения из CLI).
2. **Генерация данных** — вызывается сэмплер для выбранной системы. Для `two_gaussians`: ψ = (G₁ + G₂)/√2, P(x) = |ψ|²; генерируется N точек (100k) только из P(x), без ψ. Данные — массив формы (N, 1).
3. **Создание модели** — RealNVP: несколько блоков coupling (чередующиеся маски). В каждом блоке две подсети s_net и t_net (scale и shift); они зависят только от «незамаскированной» части входа.
4. **DataLoader** — батчи по 1024 сэмпла, перемешивание каждый эпоху.
5. **Цикл по эпохам** (по умолчанию 100):
   - для каждого батча: `x` → модель → `log_prob(x)` → loss = `-log_prob(x).mean()` (NLL);
   - backward, шаг Adam (lr=1e-3);
   - в TensorBoard пишется NLL каждые 100 шагов;
   - каждые 10 эпох сохраняется чекпоинт в `runs/exp1/ckpt_epoch_10.pt` (и т.д.).

**Итог:** в `runs/exp1/` появятся чекпоинты и логи для TensorBoard.

---

## Шаг 2. Просмотр кривой обучения (TensorBoard)

```bash
tensorboard --logdir runs/
```

Открыть в браузере (обычно http://localhost:6006). Смотреть графики `train/nll` и `epoch/nll` — они должны падать.

**Что происходит:** TensorBoard читает события из `runs/exp1/` и рисует метрики по шагам/эпохам.

---

## Шаг 3. Оценка модели

```bash
python3 run_eval.py runs/exp1/ckpt_epoch_100.pt --n_eval 50000 --out report.json
```

**Что происходит:** загружается чекпоинт, модель генерирует 50k сэмплов и заново сэмплируется «истинное» распределение. Считаются метрики: KL, JS, Wasserstein, overlap гистограмм, MMD между истинными и сгенерированными сэмплами. Результат выводится в консоль и (при указании `--out`) сохраняется в JSON.

---

## Шаг 4. Визуализация плотности и сэмплов

```bash
python3 experiments/visualize_1d.py runs/exp1/ckpt_epoch_100.pt --system two_gaussians --out plot_1d.png
```

**Что происходит:** по чекпоинту восстанавливается модель, строится сетка по x, считается истинная P(x) и гистограмма сгенерированных точек. Рисуется два графика: «истинная плотность vs обученная» и сравнение гистограмм сэмплов. В файл добавляется блок с метриками.

---

## Шаг 5. Визуализация «нейронов» (веса и преобразования потока)

```bash
python3 experiments/visualize_neurons.py runs/exp1/ckpt_epoch_100.pt --out_dir viz_neurons
```

**Что происходит:**

- **Веса:** для каждого Linear-слоя строится гистограмма весов и bias. Файл `viz_neurons/weight_histograms.png` — по одному subplot на слой (s_net/t_net по блокам). Видно, как инициализированы и как выглядят веса после обучения.
- **Преобразования потока (только RealNVP с dim ≥ 2):** по сетке по первой координате считаются выходы s_net и t_net в каждом coupling-блоке → графики `flow_scale_shift.png` (s(x) и t(x)). В 1D у RealNVP преобразуемая часть пустая, поэтому этот график для 1D не строится (остаются только гистограммы весов).
- Опции: `--no_weights` — не строить гистограммы; `--no_flow` — не строить s/t; `--x_min`, `--x_max` — диапазон для сетки в flow-графике.

---

## Краткий чеклист

| Шаг | Команда | Результат |
|-----|--------|-----------|
| 0 | `pip install -r requirements.txt` | Зависимости установлены |
| 1 | `python3 run_train.py --system two_gaussians ... --run_name exp1` | Обучение, чекпоинты в `runs/exp1/` |
| 2 | `tensorboard --logdir runs/` | Графики NLL в браузере |
| 3 | `python3 run_eval.py runs/exp1/ckpt_epoch_100.pt --out report.json` | Метрики в консоли и в `report.json` |
| 4 | `python3 experiments/visualize_1d.py runs/exp1/ckpt_epoch_100.pt --out plot_1d.png` | График плотности и сэмплов |
| 5 | `python3 experiments/visualize_neurons.py runs/exp1/ckpt_epoch_100.pt --out_dir viz_neurons` | Визуализация весов и s(x), t(x) |

---

## Другие системы

- **particle_in_box:** `--system particle_in_box`
- **harmonic_oscillator:** `--system harmonic_oscillator`
- **MAF вместо RealNVP:** `--model maf`
- **Меньше данных (быстрый тест):** `--n_samples 10000` и меньше эпох в конфиге.
