"""
Порівняння двох моделей на одному відео: наскільки результати другої збігаються з першою.

Перша модель вважається еталоном (зазвичай ONNX FP32). Для кожного кадру детекції еталона
зіставляються з детекціями другої моделі: збіг означає однаковий клас і IoU не менший за поріг.
Розмітка не потрібна, тому інструмент підходить для перевірки конвертації
(INT8, NCNN), але він не вимірює точність щодо реальних об'єктів. Для цього є eval_accuracy.py.

Показники:
  recall      яка частка детекцій еталона знайдена другою моделлю
  precision   яка частка детекцій другої моделі збігається з еталоном
  mean_iou    середній IoU збіжних рамок
  mean_dscore середня різниця впевненості для збіжних рамок

Приклад:
  python benchmarks/compare_models.py weights/yolo11n.onnx weights/yolo11n_int8.onnx --video clip1.mp4
  python benchmarks/compare_models.py weights/yolo11n.onnx weights/yolo11n_ncnn_model --video clip1.mp4
  python benchmarks/compare_models.py weights/yolo11n.onnx weights/yolo11n_int8.onnx.enc --key secret.key --video clip1.mp4 --max-frames 200
"""

import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def iou_matrix(a, b):
    """IoU між усіма парами рамок із a (N, 4+) та b (M, 4+). Повертає масив (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)

def match_frame(ref, test, iou_thr=0.5):
    """Жадібно зіставляє детекції одного кадру. Повертає список (індекс_ref, індекс_test, IoU).

    Пари перебираються від найбільшого IoU до найменшого. Кожна детекція входить
    не більш ніж в одну пару, клас має збігатися.
    """
    if len(ref) == 0 or len(test) == 0:
        return []
    iou = iou_matrix(ref, test)
    same_class = ref[:, 5][:, None] == test[:, 5][None, :]
    iou = np.where(same_class, iou, 0.0)
    pairs, used_r, used_t = [], set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-iou, axis=None), iou.shape))[0]
    for i, j in order:
        if iou[i, j] < iou_thr:
            break
        if i in used_r or j in used_t:
            continue
        used_r.add(i)
        used_t.add(j)
        pairs.append((int(i), int(j), float(iou[i, j])))
    return pairs

def compare(ref_list, test_list, iou_thr=0.5):
    """Порівнює результати двох детекторів на однакових кадрах (списки масивів (N, 6))."""
    if len(ref_list) != len(test_list):
        raise ValueError("Кількість кадрів у двох списках різна")
    n_ref = n_test = matched = 0
    ious, dscores = [], []
    for ref, test in zip(ref_list, test_list):
        pairs = match_frame(ref, test, iou_thr)
        n_ref += len(ref)
        n_test += len(test)
        matched += len(pairs)
        for i, j, v in pairs:
            ious.append(v)
            dscores.append(abs(float(ref[i, 4]) - float(test[j, 4])))
    return {
        "frames": len(ref_list),
        "ref_detections": n_ref,
        "test_detections": n_test,
        "matched": matched,
        "recall": matched / n_ref if n_ref else float("nan"),
        "precision": matched / n_test if n_test else float("nan"),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "mean_dscore": float(np.mean(dscores)) if dscores else float("nan"),
    }

def collect(detector, frames, warmup=3):
    """Проганяє детектор по кадрах. Повертає (список детекцій, список часу inference у мс).

    Перші warmup запусків виконуються на першому кадрі й не враховуються в часі.
    """
    frames = list(frames)
    for _ in range(warmup):
        detector.detect(frames[0])
    dets, times = [], []
    for frame in frames:
        d, t = detector.detect(frame)
        dets.append(d)
        times.append(t["inference"])
    return dets, times

def format_report(name_ref, name_test, r):
    return "\n".join([
        f"Еталон: {name_ref}",
        f"Модель: {name_test}",
        f"Кадрів: {r['frames']}, детекцій еталона: {r['ref_detections']}, "
        f"детекцій моделі: {r['test_detections']}, збігів: {r['matched']}",
        f"  recall:      {r['recall']:.3f}",
        f"  precision:   {r['precision']:.3f}",
        f"  mean IoU:    {r['mean_iou']:.3f}",
        f"  mean |Δscore|: {r['mean_dscore']:.3f}",
    ])

def main():
    from onboard.detectors.factory import create_detector
    from onboard.sources.video_file import VideoFileSource
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", help="еталонна модель (файл .onnx, .onnx.enc або папка NCNN)")
    ap.add_argument("model", help="модель, яку порівнюємо з еталоном")
    ap.add_argument("--key", default=None, help="ключ, якщо одна з моделей зашифрована")
    ap.add_argument("--video", required=True)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--iou", type=float, default=0.5, help="поріг IoU для збігу рамок")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    frames = list(VideoFileSource(a.video, max_frames=a.max_frames).frames())
    results = []
    for path in (a.reference, a.model):
        det = create_detector(path, a.key, imgsz=a.imgsz, conf=a.conf, threads=a.threads)
        results.append(collect(det, frames))
        print(f"{path}: inference {np.mean(results[-1][1]):.1f} мс")
    print(format_report(a.reference, a.model, compare(results[0][0], results[1][0], a.iou)))

if __name__ == "__main__":
    main()