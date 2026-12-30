"""
Порівняльна таблиця моделей на одному відео: розмір, швидкодія детектора і збіг з еталоном.

Перша модель у списку вважається еталоном (зазвичай ONNX FP32), решта порівнюються з нею.
Для кожної моделі вимірюється час окремих етапів детектора (без трекера) і рахується
збіг детекцій з еталоном так само, як у compare_models.py.
Результат друкується таблицею і зберігається в CSV, з якого будуються таблиці для роботи.

Приклад:
  python benchmarks/bench_models.py weights/yolo11n.onnx weights/yolo11n_int8.onnx \
      weights/yolo11n_ncnn_model --video clip1.mp4 --max-frames 200 --out models.csv
Для зашифрованих моделей додається --key secret.key
"""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.compare_models import compare

STAGES = ("preprocess", "inference", "postprocess")
COLUMNS = ["model", "backend", "size_mb", "frames", "preprocess_ms", "inference_ms",
           "inference_p95_ms", "postprocess_ms", "total_ms", "detector_fps",
           "recall", "precision", "mean_iou"]

def model_size_mb(path):
    """Розмір моделі в МБ: розмір файлу або сума розмірів файлів у папці (для NCNN)."""
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.iterdir() if f.is_file()) / 1e6
    return p.stat().st_size / 1e6

def benchmark_model(detector, frames, warmup=3):
    """Проганяє детектор по кадрах. Повертає (список детекцій, словник {етап: список мс})."""
    for _ in range(warmup):                      # перші запуски повільніші, їх не рахуємо
        detector.detect(frames[0])
    dets, timings = [], {s: [] for s in STAGES}
    for frame in frames:
        d, t = detector.detect(frame)
        dets.append(d)
        for s in STAGES:
            timings[s].append(t[s])
    return dets, timings

def make_row(name, backend, size_mb, timings, dets, ref_dets, iou_thr=0.5):
    """Один рядок результатів. Для еталона ref_dets збігається з dets, тож збіг дорівнює 1."""
    mean = {s: float(np.mean(timings[s])) for s in STAGES}
    total = sum(mean.values())
    agree = compare(ref_dets, dets, iou_thr)
    return {
        "model": name,
        "backend": backend,
        "size_mb": round(size_mb, 2),
        "frames": len(dets),
        "preprocess_ms": round(mean["preprocess"], 2),
        "inference_ms": round(mean["inference"], 2),
        "inference_p95_ms": round(float(np.percentile(timings["inference"], 95)), 2),
        "postprocess_ms": round(mean["postprocess"], 2),
        "total_ms": round(total, 2),
        "detector_fps": round(1000.0 / total, 1) if total > 0 else float("inf"),
        "recall": round(agree["recall"], 3),
        "precision": round(agree["precision"], 3),
        "mean_iou": round(agree["mean_iou"], 3),
    }

def format_table(rows):
    head = (f"{'модель':<32} {'МБ':>6} {'infer мс':>9} {'p95':>7} {'FPS дет.':>9} "
            f"{'recall':>7} {'precision':>10} {'IoU':>6}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['model'][:32]:<32} {r['size_mb']:>6.1f} {r['inference_ms']:>9.1f} "
                     f"{r['inference_p95_ms']:>7.1f} {r['detector_fps']:>9.1f} "
                     f"{r['recall']:>7.3f} {r['precision']:>10.3f} {r['mean_iou']:>6.3f}")
    return "\n".join(lines)

def run_benchmark(models, frames, create, key=None, warmup=3, iou_thr=0.5):
    """models: список шляхів; create(path, key) створює детектор. Повертає список рядків."""
    rows, ref_dets = [], None
    for path in models:
        detector = create(path, key)
        backend = type(detector).__name__.replace("Detector", "").lower()
        dets, timings = benchmark_model(detector, frames, warmup)
        if ref_dets is None:
            ref_dets = dets
        rows.append(make_row(Path(path).name, backend, model_size_mb(path),
                             timings, dets, ref_dets, iou_thr))
    return rows

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

def main():
    from onboard.detectors.factory import create_detector
    from onboard.sources.video_file import VideoFileSource

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="моделі; перша є еталоном")
    ap.add_argument("--key", default=None)
    ap.add_argument("--video", required=True)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iou", type=float, default=0.5, help="поріг IoU для збігу рамок")
    ap.add_argument("--out", default="models.csv")
    a = ap.parse_args()

    frames = list(VideoFileSource(a.video, max_frames=a.max_frames).frames())
    print(f"Кадрів: {len(frames)}, потоків: {a.threads}")

    def create(path, key):
        return create_detector(path, key, imgsz=a.imgsz, conf=a.conf, threads=a.threads)

    rows = run_benchmark(a.models, frames, create, a.key, a.warmup, a.iou)
    print(format_table(rows))
    save_csv(rows, a.out)
    print("Збережено:", a.out)

if __name__ == "__main__":
    main()
