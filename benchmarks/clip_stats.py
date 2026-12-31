"""
Статистика детекцій на відео з БПЛА (без розмітки): наскільки відео відрізняється від навчального датасету.

Розмітки для відео немає, тому точність порахувати неможливо. Але можна побачити дві речі:
1. Як кількість детекцій залежить від порога впевненості. Якщо детекцій багато при низькому
   порозі і майже зникають при 0.25, модель погано впевнена в тому, що бачить на відео.
2. Який розмір мають знайдені об'єкти. У навчальному датасеті об'єкти займали в середньому
   54% кадру. Якщо на відео вони займають частки відсотка, це і є розбіжність між даними
   й задачею (domain gap), через яку модель може гірше розпізнавати техніку з дрона.

Модель запускається один раз із низьким порогом (--min-conf), а решта порогів
перераховується з того самого результату.

Приклад:
  python benchmarks/clip_stats.py weights/yolo11n.onnx --video clip1.mp4 clip2.mp4 --max-frames 200
"""

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TRAIN_AREA_PERCENT = 54.25                 # середня площа об'єкта в навчальному датасеті, % кадру
THRESHOLDS = (0.1, 0.25, 0.4, 0.5, 0.7)
COLUMNS = ["video", "conf", "frames", "dets_per_frame", "frames_with_dets_percent",
           "mean_score", "classes"]

def collect(detector, frames):
    """Проганяє детектор по кадрах. Повертає (список детекцій по кадрах, площа кадру в пікселях)."""
    dets, area = [], None
    for frame in frames:
        area = frame.shape[0] * frame.shape[1]
        dets.append(detector.detect(frame)[0])
    return dets, area

def counts_by_threshold(dets, thresholds=THRESHOLDS, names=None):
    """Для кожного порога: детекцій на кадр, частка кадрів хоча б з однією детекцією, середня впевненість, класи."""
    rows = []
    n = len(dets)
    for t in thresholds:
        kept = [d[d[:, 4] >= t] for d in dets]
        total = sum(len(k) for k in kept)
        scores = np.concatenate([k[:, 4] for k in kept]) if total else np.zeros(0)
        classes = np.concatenate([k[:, 5] for k in kept]).astype(int) if total else np.zeros(0, int)
        by_class = {}
        for c in np.unique(classes):
            label = names[c] if names and c < len(names) else str(c)
            by_class[label] = int((classes == c).sum())
        rows.append({"conf": t, "frames": n,
                     "dets_per_frame": total / n if n else 0.0,
                     "frames_with_dets_percent": 100.0 * sum(len(k) > 0 for k in kept) / n if n else 0.0,
                     "mean_score": float(scores.mean()) if total else 0.0,
                     "classes": by_class})
    return rows

def size_stats(dets, frame_area, conf):
    """Розмір рамок із впевненістю не нижче conf у відсотках площі кадру.

    Повертає словник: count, median, mean, small_percent (частка рамок менших за 1% кадру).
    """
    boxes = [d[d[:, 4] >= conf] for d in dets]
    boxes = np.concatenate(boxes) if boxes else np.zeros((0, 6))
    if len(boxes) == 0 or not frame_area:
        return {"count": 0, "median": 0.0, "mean": 0.0, "small_percent": 0.0}
    percent = 100.0 * (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / frame_area
    return {"count": int(len(boxes)), "median": float(np.median(percent)),
            "mean": float(percent.mean()), "small_percent": float(100.0 * (percent < 1.0).mean())}

def format_report(video, rows, sizes, ref_conf, train_area=TRAIN_AREA_PERCENT):
    lines = [f"Відео: {video}",
             f"{'conf':>6} {'дет/кадр':>9} {'кадрів з дет., %':>17} {'сер. впевн.':>12}  класи"]
    for r in rows:
        classes = ", ".join(f"{k}: {v}" for k, v in r["classes"].items()) or "-"
        lines.append(f"{r['conf']:>6.2f} {r['dets_per_frame']:>9.2f} "
                     f"{r['frames_with_dets_percent']:>17.1f} {r['mean_score']:>12.3f}  {classes}")
    if sizes["count"]:
        lines.append(f"Розмір рамок при conf>={ref_conf}: медіана {sizes['median']:.2f}% кадру, "
                     f"середнє {sizes['mean']:.2f}%, менших за 1% кадру: {sizes['small_percent']:.0f}% "
                     f"(у навчальному датасеті в середньому {train_area}%)")
    else:
        lines.append(f"При conf>={ref_conf} об'єктів не знайдено")
    return "\n".join(lines)

def save_csv(rows_by_video, path):
    """rows_by_video: [(відео, рядки counts_by_threshold)]."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for video, rows in rows_by_video:
            for r in rows:
                w.writerow({"video": video, "conf": r["conf"], "frames": r["frames"],
                            "dets_per_frame": round(r["dets_per_frame"], 3),
                            "frames_with_dets_percent": round(r["frames_with_dets_percent"], 1),
                            "mean_score": round(r["mean_score"], 3),
                            "classes": "; ".join(f"{k}={v}" for k, v in r["classes"].items())})

def main():
    from onboard.detectors.factory import create_detector
    from onboard.sources.video_file import VideoFileSource

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--video", nargs="+", required=True)
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--min-conf", type=float, default=0.05, help="поріг, з яким запускається модель")
    ap.add_argument("--ref-conf", type=float, default=0.25, help="поріг для статистики розмірів")
    ap.add_argument("--key", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--train-area", type=float, default=TRAIN_AREA_PERCENT,
                    help="середня площа об'єкта в навчальному датасеті, %% кадру")
    ap.add_argument("--out", default=None, help="зберегти таблицю в CSV")
    a = ap.parse_args()

    detector = create_detector(a.model, a.key, imgsz=a.imgsz, conf=a.min_conf, iou=a.iou,
                               threads=a.threads)
    thresholds = sorted({t for t in THRESHOLDS if t >= a.min_conf} | {a.ref_conf})
    saved = []
    for video in a.video:
        frames = list(VideoFileSource(video, max_frames=a.max_frames).frames())
        dets, area = collect(detector, frames)
        rows = counts_by_threshold(dets, thresholds, detector.names)
        print(format_report(Path(video).name, rows, size_stats(dets, area, a.ref_conf),
                            a.ref_conf, a.train_area))
        print()
        saved.append((Path(video).name, rows))
    if a.out:
        save_csv(saved, a.out)
        print("Збережено:", a.out)

if __name__ == "__main__":
    main()
