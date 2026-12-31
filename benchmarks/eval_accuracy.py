"""
Оцінка точності моделей на розміченому датасеті: mAP@0.5, mAP@0.5:0.95, precision, recall, AP по класах.

Усі моделі (PyTorch .pt, ONNX FP32 і INT8, NCNN) оцінюються однаково: через детектори
з onboard/detectors і ті самі метрики з eval_metrics.py. Тому різницю в результатах
дає лише формат моделі. Датасет задається файлом data.yaml у форматі ultralytics.

Перша модель у списку вважається еталоном (зазвичай .pt), у таблиці для решти
додається різниця mAP відносно неї.

Числа можуть бути трохи нижчими за ті, що друкує `yolo val`. Метрики тут рахуються за тією
самою формулою (на однакових детекціях результат збігається з ultralytics), але `yolo val`
дозволяє одному кандидату мати кілька класів одразу (multi-label NMS) і готує кадри
дещо інакше. Детектори ж на борту, як і тут, дають один клас на кандидата. Порівнювати між
собою слід моделі, оцінені цим скриптом, а не з числами з Colab.

Для коректних кривих precision-recall поріг впевненості встановлюється дуже низьким
(--conf 0.001), а поріг NMS береться як у ultralytics (--iou 0.7). Це не ті значення,
з якими модель працює на борту (0.25 і 0.45): для оцінки потрібні всі кандидати.

Приклад:
  python benchmarks/eval_accuracy.py weights/yolo11n.pt weights/yolo11n.onnx \
      weights/yolo11n_int8.onnx weights/yolo11n_ncnn_model --data data/data.yaml --out accuracy.csv
Для зашифрованих моделей додається --key secret.key
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.eval_dataset import iter_samples, list_images, load_data_yaml
from benchmarks.eval_metrics import Accumulator

MAX_DET = 300                                    # скільки детекцій на зображення враховується (як в ultralytics)
COLUMNS = ["model", "backend", "size_mb", "images", "objects", "map50", "map50_95",
           "precision", "recall", "delta_map50", "delta_map50_95", "inference_ms"]

def model_size_mb(path):
    """Розмір моделі в МБ: файл або сума файлів у папці (NCNN)."""
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.iterdir() if f.is_file()) / 1e6
    return p.stat().st_size / 1e6

def evaluate(detector, samples, num_classes=None, max_det=MAX_DET):
    """Проганяє детектор по зображеннях і рахує метрики.

    samples: ітератор (шлях, кадр, розмітка). Повертає (метрики, акумулятор, середній час inference в мс).
    """
    acc = Accumulator()
    infer = []
    for _, frame, gt in samples:
        dets, timings = detector.detect(frame)
        if len(dets) > max_det:                  # залишаємо найвпевненіші
            dets = dets[np.argsort(-dets[:, 4])[:max_det]]
        acc.add(dets, gt)
        infer.append(timings["inference"])
    return acc.compute(), acc, float(np.mean(infer))

def make_row(name, backend, size_mb, metrics, inference_ms, reference=None):
    """Рядок результатів. reference: метрики еталона (для стовпців різниці) або None."""
    ref = reference or metrics
    return {
        "model": name, "backend": backend, "size_mb": round(size_mb, 2),
        "images": metrics["images"], "objects": metrics["objects"],
        "map50": round(metrics["map50"], 4), "map50_95": round(metrics["map"], 4),
        "precision": round(metrics["precision"], 4), "recall": round(metrics["recall"], 4),
        "delta_map50": round(metrics["map50"] - ref["map50"], 4),
        "delta_map50_95": round(metrics["map"] - ref["map"], 4),
        "inference_ms": round(inference_ms, 1),
    }

def format_table(rows):
    head = (f"{'модель':<32} {'МБ':>6} {'mAP50':>7} {'mAP50-95':>9} {'P':>6} {'R':>6} "
            f"{'ΔmAP50':>8} {'ΔmAP50-95':>10} {'infer мс':>9}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['model'][:32]:<32} {r['size_mb']:>6.1f} {r['map50']:>7.3f} "
                     f"{r['map50_95']:>9.3f} {r['precision']:>6.3f} {r['recall']:>6.3f} "
                     f"{r['delta_map50']:>+8.3f} {r['delta_map50_95']:>+10.3f} {r['inference_ms']:>9.1f}")
    return "\n".join(lines)

def format_per_class(results, names):
    """Таблиця AP@0.5 по класах: рядок на модель, стовпець на клас. results: [(назва, метрики)]."""
    classes = sorted({c for _, m in results for c in m["per_class"]})
    labels = [str(names[c]) if c < len(names) else str(c) for c in classes]
    head = f"{'AP50 по класах':<32} " + " ".join(f"{l[:10]:>10}" for l in labels)
    lines = [head, "-" * len(head)]
    for name, m in results:
        cells = [f"{m['per_class'][c]['ap50']:>10.3f}" if c in m["per_class"] else f"{'-':>10}"
                 for c in classes]
        lines.append(f"{name[:32]:<32} " + " ".join(cells))
    counts = {c: next(m["per_class"][c]["n_gt"] for _, m in results if c in m["per_class"])
              for c in classes}
    lines.append(f"{'об\'єктів у розмітці':<32} " + " ".join(f"{counts[c]:>10d}" for c in classes))
    return "\n".join(lines)

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

def run_evaluation(models, images, names, create, key=None, warmup=3):
    """models: шляхи; create(path, key) створює детектор. Повертає (рядки, [(назва, метрики)])."""
    rows, results, reference = [], [], None
    for path in models:
        detector = create(path, key)
        backend = type(detector).__name__.replace("Detector", "").lower()
        first = next(iter_samples(images[:1], len(names)))[1]
        for _ in range(warmup):                  # перші запуски повільніші, їх не рахуємо
            detector.detect(first)
        metrics, _, infer = evaluate(detector, iter_samples(images, len(names)), len(names))
        reference = reference or metrics
        name = Path(path).name
        rows.append(make_row(name, backend, model_size_mb(path), metrics, infer, reference))
        results.append((name, metrics))
    return rows, results

def main():
    from onboard.detectors.factory import create_detector

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="моделі; перша є еталоном")
    ap.add_argument("--data", required=True, help="файл data.yaml датасету")
    ap.add_argument("--split", default="val", help="частина датасету: val (за замовчуванням), test, train")
    ap.add_argument("--max-images", type=int, default=None, help="обмежити кількість зображень")
    ap.add_argument("--key", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7, help="поріг NMS")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None, help="зберегти таблицю в CSV")
    a = ap.parse_args()

    data = load_data_yaml(a.data)
    images = list_images(data, a.split)[:a.max_images]
    print(f"Зображень: {len(images)} ({a.split}), класів: {len(data['names'])}, "
          f"conf={a.conf}, iou={a.iou}")

    def create(path, key):
        return create_detector(path, key, imgsz=a.imgsz, conf=a.conf, iou=a.iou, threads=a.threads)

    rows, results = run_evaluation(a.models, images, data["names"], create, a.key)
    print(format_table(rows))
    print()
    print(format_per_class(results, data["names"]))
    if a.out:
        save_csv(rows, a.out)
        print("Збережено:", a.out)

if __name__ == "__main__":
    main()
