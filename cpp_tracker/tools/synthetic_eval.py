"""Оцінка трекера на синтетичній сцені (запуск: python tools/synthetic_eval.py).

Створюється кілька об'єктів, що рівномірно рухаються. "Детектор" інколи
пропускає об'єкт, додає шум і хибні спрацювання. Для кожного режиму
(детектор на кожному кадрі, на кожному 2-му, на кожному 4-му) друкуємо:
  id_switches - скільки разів ID об'єкта змінився
  coverage    - частка кадрів, на яких об'єкт знайдено на виході
  update_ms / predict_ms - час на один кадр
"""
import os
import sys
import time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mytracker  # noqa: E402

def make_scene(n_obj, n_frames, seed):
    rng = np.random.default_rng(seed)
    pos = rng.uniform([100, 100], [1500, 800], size=(n_obj, 2))
    vel = rng.uniform(-4, 4, size=(n_obj, 2))
    size = rng.uniform([30, 25], [90, 70], size=(n_obj, 2))
    truth = np.zeros((n_frames, n_obj, 4))
    for f in range(n_frames):
        for k in range(2):  # відбивання від меж кадру
            hit = (pos[:, k] < 50) | (pos[:, k] > 1700 - 800 * k)
            vel[hit, k] *= -1
        pos += vel
        truth[f, :, 0:2] = pos
        truth[f, :, 2:4] = pos + size
    hidden = np.zeros((n_frames, n_obj), dtype=bool)  # короткі "перекриття"
    for k in range(n_obj):
        start = rng.integers(20, n_frames - 20)
        hidden[start:start + 8, k] = True
    return truth, hidden, rng

def fake_detector(truth_f, hidden_f, rng):
    rows = []
    for k in range(len(truth_f)):
        if hidden_f[k] or rng.random() < 0.08:  # пропуск
            continue
        box = truth_f[k] + rng.normal(0, 1.5, 4)  # шум
        rows.append([*box, rng.uniform(0.3, 0.95), k % 4])
    for _ in range(rng.integers(0, 3)):  # хибні спрацювання зі слабким score
        x, y = rng.uniform(0, 1600), rng.uniform(0, 900)
        rows.append([x, y, x + 50, y + 40, rng.uniform(0.12, 0.55), 0])
    return np.array(rows, dtype=np.float32).reshape(-1, 6)

def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def evaluate(n_obj=10, n_frames=300, stride=1, seed=0):
    truth, hidden, rng = make_scene(n_obj, n_frames, seed)
    tracker = mytracker.Tracker()
    last_id, switches, found, total = {}, 0, 0, 0
    t_update, t_predict = [], []
    for f in range(n_frames):
        t0 = time.perf_counter()
        if f % stride == 0:
            out = tracker.update(fake_detector(truth[f], hidden[f], rng))
            t_update.append(time.perf_counter() - t0)
        else:
            out = tracker.predict()
            t_predict.append(time.perf_counter() - t0)
        if f < 10:
            continue
        for k in range(n_obj):
            total += 1
            best, best_id = 0.5, None
            for row in out:
                value = iou(truth[f, k], row[1:5])
                if value > best:
                    best, best_id = value, int(row[0])
            if best_id is None:
                continue
            found += 1
            if k in last_id and last_id[k] != best_id:
                switches += 1
            last_id[k] = best_id
    return {
        "objects": n_obj,
        "stride": stride,
        "id_switches": switches,
        "coverage": round(found / total, 3),
        "update_ms": round(1000 * float(np.mean(t_update)), 4),
        "predict_ms": round(1000 * float(np.mean(t_predict)), 4) if t_predict else "-",
    }

if __name__ == "__main__":
    print("Якість (10 об'єктів, 300 кадрів):")
    for s in (1, 2, 4):
        print(evaluate(10, 300, s))
    print("\nШвидкість при різній кількості об'єктів:")
    for n in (10, 50, 200):
        print(evaluate(n, 200, 1))
