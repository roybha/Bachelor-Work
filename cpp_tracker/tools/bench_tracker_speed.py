"""
Швидкість трекера: C++ модуль mytracker проти такої самої логіки на Python (tools/py_bytetrack.py).

Для різної кількості об'єктів у кадрі вимірюється час одного виклику:
  update   кадр із детекціями (зіставлення, фільтр Калмана, життєвий цикл треків)
  predict  кадр без детекцій (лише прогноз руху)
Детекції беруться з синтетичної сцени (tools/synthetic_eval.py): об'єкти рухаються, детектор
інколи пропускає їх, додає шум і хибні спрацювання. Усі детекції готуються наперед, тому в
час входить лише робота трекера. Одночасно перевіряється, що Python-версія видає ті самі ID, що й C++.

Рядки таблиці:
  C++              mytracker (pybind11)
  Python           та сама логіка на Python, власний угорський алгоритм
  Python+SciPy     те саме, але пари підбирає scipy.optimize.linear_sum_assignment (якщо scipy встановлено)
Стовпець "у рази" показує, у скільки разів рядок повільніший за C++.

Python-версія це пряме перенесення C++ коду без оптимізацій, тому в рази це оцінка для такого
перенесення, а не для будь-якого Python-трекера. Висновки для роботи роблять за вимірами на
Raspberry Pi 5.

Приклад:
  python tools/bench_tracker_speed.py
  python tools/bench_tracker_speed.py --objects 10 50 100 --frames 300 --repeats 3 --out output/tracker_speed.csv
"""

import argparse
import csv
import os
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import mytracker                                 # noqa: E402
from py_bytetrack import PyTracker              # noqa: E402
from synthetic_eval import fake_detector, make_scene   # noqa: E402
MIN_FRAMES = 50
COLUMNS = ["objects", "tracker", "update_mean_us", "update_p95_us", "predict_mean_us",
           "predict_p95_us", "slowdown_update", "slowdown_predict", "same_ids_as_cpp"]

def make_detections(n_obj, n_frames, seed=0):
    """Готує наперед детекції синтетичної сцени: список масивів (N, 6) по кадрах."""
    if n_frames < MIN_FRAMES:
        raise ValueError(f"У сцені має бути щонайменше {MIN_FRAMES} кадрів (потрібно для короткочасних перекриттів)")
    truth, hidden, rng = make_scene(n_obj, n_frames, seed)
    return [fake_detector(truth[f], hidden[f], rng) for f in range(n_frames)]

def has_scipy():
    try:
        import scipy.optimize  # noqa: F401
        return True
    except ImportError:
        return False

def trackers(include_scipy=True):
    """Трекери для порівняння: назва -> функція, що створює новий трекер."""
    result = {"C++": mytracker.Tracker, "Python": PyTracker}
    if include_scipy and has_scipy():
        result["Python+SciPy"] = lambda: PyTracker(assign="scipy")
    return result

def time_tracker(factory, detections, predict_calls=100):
    """Проганяє трекер по кадрах. Повертає (час update в мкс, час predict в мкс, ID по кадрах)."""
    tracker = factory()
    update_us, ids = [], []
    for d in detections:
        t0 = time.perf_counter()
        out = tracker.update(d)
        update_us.append((time.perf_counter() - t0) * 1e6)
        ids.append(sorted(int(i) for i in out[:, 0]))
    predict_us = []
    for _ in range(predict_calls):
        t0 = time.perf_counter()
        tracker.predict()
        predict_us.append((time.perf_counter() - t0) * 1e6)
    return update_us, predict_us, ids

def run_benchmark(object_counts=(5, 10, 20, 50, 100), n_frames=300, repeats=3, seed=0,
                  include_scipy=True, predict_calls=100):
    """Повертає рядки таблиці (по одному на пару кількість об'єктів / трекер)."""
    rows = []
    for n_obj in object_counts:
        detections = make_detections(n_obj, n_frames, seed)
        per_tracker, reference_ids = {}, None
        for name, factory in trackers(include_scipy).items():
            factory()                                      # прогрів: перший виклик може бути повільнішим
            update_all, predict_all = [], []
            for _ in range(repeats):
                update_us, predict_us, ids = time_tracker(factory, detections, predict_calls)
                update_all += update_us
                predict_all += predict_us
            reference_ids = reference_ids or ids
            per_tracker[name] = (np.array(update_all), np.array(predict_all), ids == reference_ids)
        base_update = per_tracker["C++"][0].mean()
        base_predict = per_tracker["C++"][1].mean()
        for name, (upd, prd, same) in per_tracker.items():
            rows.append({
                "objects": n_obj, "tracker": name,
                "update_mean_us": round(float(upd.mean()), 1),
                "update_p95_us": round(float(np.percentile(upd, 95)), 1),
                "predict_mean_us": round(float(prd.mean()), 1),
                "predict_p95_us": round(float(np.percentile(prd, 95)), 1),
                "slowdown_update": round(float(upd.mean() / base_update), 1),
                "slowdown_predict": round(float(prd.mean() / base_predict), 1),
                "same_ids_as_cpp": bool(same),
            })
    return rows

def format_table(rows):
    head = (f"{'об\'єктів':>9} {'трекер':<13} {'update мкс':>11} {'p95':>9} {'у рази':>7} | "
            f"{'predict мкс':>12} {'p95':>9} {'у рази':>7} | {'ID як у C++':>12}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['objects']:>9d} {r['tracker']:<13} {r['update_mean_us']:>11.1f} "
                     f"{r['update_p95_us']:>9.1f} {r['slowdown_update']:>7.1f} | "
                     f"{r['predict_mean_us']:>12.1f} {r['predict_p95_us']:>9.1f} "
                     f"{r['slowdown_predict']:>7.1f} | {'так' if r['same_ids_as_cpp'] else 'НІ':>12}")
    return "\n".join(lines)

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", type=int, nargs="+", default=[5, 10, 20, 50, 100],
                    help="кількості об'єктів у кадрі")
    ap.add_argument("--frames", type=int, default=300, help="кадрів у сцені")
    ap.add_argument("--repeats", type=int, default=3, help="скільки разів повторити прогін")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-scipy", action="store_true", help="не вимірювати варіант із SciPy")
    ap.add_argument("--out", default=None, help="зберегти таблицю в CSV")
    a = ap.parse_args()
    rows = run_benchmark(a.objects, a.frames, a.repeats, a.seed, not a.no_scipy)
    print(f"Кадрів у сцені: {a.frames}, повторів: {a.repeats}")
    print(format_table(rows))
    if a.out:
        save_csv(rows, a.out)
        print("Збережено:", a.out)

if __name__ == "__main__":
    main()
