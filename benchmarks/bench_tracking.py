"""
Стабільність треків у різних режимах пайплайна на одному відео.

Одне відео проганяється в кількох режимах:
  sync-1, sync-2, sync-4   детектор на кожному 1-му, 2-му, 4-му кадрі, на решті кадрів трекер лише прогнозує
  async                    детектор працює в окремому потоці, запізнення компенсується
  async-nocomp             те саме без компенсації запізнення (для порівняння)

Перший режим у списку є еталоном: зазвичай це sync-1, де детектор бачить кожен кадр.
Розмічених треків немає, тому решта режимів порівнюється з ним (див. tracking_metrics.py).

Для кожного режиму в таблиці:
  FPS, середній і p95 час обробки кадру в головному циклі (у sync він включає детектор,
  у async ні, бо детектор працює окремо), запізнення результатів детектора в async (lag, age),
  стабільність треків (унікальні ID, середня довжина, розриви, короткі треки) і збіг з еталоном
  (середній IoU, recall, precision, перемикання ID).

У режимі async кадри подаються з частотою відео, як з камери (для цього --no-pace вимикає паузи),
тому результат залежить від швидкості детектора на цьому комп'ютері. Вимірювання для роботи
виконуються на Raspberry Pi 5.

Приклад:
  python benchmarks/bench_tracking.py weights/yolo11n.onnx --video clip1.mp4 --max-frames 150
  python benchmarks/bench_tracking.py weights/yolo11n.onnx --video clip1.mp4 --configs sync-1 sync-4 async
"""

import argparse
import csv
import sys
import time
from pathlib import Path
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.tracking_metrics import compare_with_reference, track_stats
from onboard.pipeline import iter_async, iter_sync
from onboard.sinks.local_benchmark import summarize
DEFAULT_CONFIGS = ["sync-1", "sync-2", "sync-4", "async", "async-nocomp"]
COLUMNS = ["config", "frames", "detections", "fps", "total_mean_ms", "total_p95_ms",
           "lag_mean", "age_ms_mean", "unique_ids", "tracks_per_frame", "mean_track_length",
           "fragmented_percent", "short_percent", "mean_iou", "recall", "precision", "id_switches"]

def parse_config(name):
    """Розбирає назву режиму: sync-N, async або async-nocomp. Повертає (режим, N, компенсація)."""
    if name == "async":
        return "async", 1, True
    if name == "async-nocomp":
        return "async", 1, False
    if name.startswith("sync-"):
        try:
            every = int(name[5:])
        except ValueError:
            every = 0
        if every >= 1:
            return "sync", every, True
    raise ValueError(f"Невідомий режим {name!r}: очікується sync-N (N >= 1), async або async-nocomp")

def run_config(name, frames, detector, tracker, fps=None):
    """Проганяє один режим. Повертає (записи по кадрах, реальний час у секундах)."""
    mode, every, compensate = parse_config(name)
    start = time.perf_counter()
    if mode == "sync":
        stream = iter_sync(frames, detector, tracker, every)
    else:
        stream = iter_async(frames, detector, tracker, fps=fps, compensate=compensate)
    records = [record for _, record in stream]
    return records, time.perf_counter() - start

def make_row(name, records, wall_seconds, reference=None):
    """Рядок результатів режиму. reference: записи еталона (для стовпців порівняння) або None."""
    s = summarize(records, wall_seconds)
    t = track_stats(records)
    c = compare_with_reference(reference if reference is not None else records, records)
    return {
        "config": name, "frames": s["frames"], "detections": s["detections"],
        "fps": round(s["fps"], 1),
        "total_mean_ms": round(s["total_ms_mean"], 2), "total_p95_ms": round(s["total_ms_p95"], 2),
        "lag_mean": round(s["lag_frames_mean"], 2), "age_ms_mean": round(s["age_ms_mean"], 1),
        "unique_ids": t["unique_ids"], "tracks_per_frame": round(t["tracks_per_frame"], 2),
        "mean_track_length": round(t["mean_track_length"], 1),
        "fragmented_percent": round(t["fragmented_percent"], 1),
        "short_percent": round(t["short_percent"], 1),
        "mean_iou": round(c["mean_iou"], 3), "recall": round(c["recall"], 3),
        "precision": round(c["precision"], 3), "id_switches": c["id_switches"],
    }

def run_benchmark(configs, make_frames, detector, make_tracker, fps=None, warmup=3):
    """Проганяє всі режими. make_frames() і make_tracker() створюють свіжі кадри й трекер для кожного режиму.

    Перший режим вважається еталоном. Повертає список рядків.
    """
    for name in configs:
        parse_config(name)                           # помилка в назві виявляється до початку роботи
    first = next(iter(make_frames()))
    for _ in range(warmup):                          # перші запуски моделі повільніші, їх не рахуємо
        detector.detect(first)
    rows, reference = [], None
    for name in configs:
        records, wall = run_config(name, make_frames(), detector, make_tracker(), fps)
        reference = reference if reference is not None else records
        rows.append(make_row(name, records, wall, reference))
    return rows

def format_table(rows):
    head = (f"{'режим':<13} {'FPS':>6} {'кадр мс':>8} {'p95':>7} {'lag':>5} {'age мс':>7} "
            f"{'ID':>4} {'довж.':>6} {'розр.%':>7} {'кор.%':>6} | {'IoU':>6} {'recall':>7} "
            f"{'prec':>6} {'ID-пер.':>8}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['config']:<13} {r['fps']:>6.1f} {r['total_mean_ms']:>8.2f} "
                     f"{r['total_p95_ms']:>7.2f} {r['lag_mean']:>5.1f} {r['age_ms_mean']:>7.1f} "
                     f"{r['unique_ids']:>4d} {r['mean_track_length']:>6.1f} "
                     f"{r['fragmented_percent']:>7.1f} {r['short_percent']:>6.1f} | "
                     f"{r['mean_iou']:>6.3f} {r['recall']:>7.3f} {r['precision']:>6.3f} "
                     f"{r['id_switches']:>8d}")
    lines.append("кадр мс, p95: час обробки кадру в головному циклі; lag, age: запізнення детектора (async); "
                 "ID: унікальні ID; довж.: середня довжина треку (кадрів); розр.%: треки з розривами; "
                 "кор.%: короткі треки; IoU, recall, prec, ID-пер.: порівняння з першим режимом")
    return "\n".join(lines)

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

def main():
    from onboard.detectors.factory import create_detector
    from onboard.sources.video_file import VideoFileSource
    from onboard.trackers.cpp_bytetrack import CppTracker

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--video", required=True)
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                    help="режими; перший є еталоном (за замовчуванням: %s)" % " ".join(DEFAULT_CONFIGS))
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"),
                    help="конфігурація, з якої беруться параметри трекера")
    ap.add_argument("--key", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-pace", action="store_true", help="у async не робити пауз між кадрами")
    ap.add_argument("--out", default=None, help="зберегти таблицю в CSV")
    a = ap.parse_args()

    tracker_cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))["tracker"]
    detector = create_detector(a.model, a.key, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                               threads=a.threads)
    fps = None if a.no_pace else VideoFileSource(a.video).fps

    def make_frames():
        return VideoFileSource(a.video, max_frames=a.max_frames).frames()

    rows = run_benchmark(a.configs, make_frames, detector, lambda: CppTracker(**tracker_cfg), fps)
    print(f"Відео: {a.video}, кадрів: {rows[0]['frames']}, еталон: {a.configs[0]}")
    print(format_table(rows))
    if a.out:
        save_csv(rows, a.out)
        print("Збережено:", a.out)

if __name__ == "__main__":
    main()
