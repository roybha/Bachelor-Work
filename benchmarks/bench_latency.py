"""
Заміри швидкодії пайплайна на відео
Приклад:
python benchmarks/bench_latency.py --model weights/yolo11n.onnx --video clip.mp4 \
      --strides 1 2 4 --max-frames 300 --out results.csv
Для .enc моделі додаємо --key secret.key
Для NCNN замість файлу вказується папка моделі:
python benchmarks/bench_latency.py --model weights/yolo11n_ncnn_model --video clip.mp4
"""

import argparse
import csv
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.detectors.factory import create_detector
from onboard.pipeline import run_sync
from onboard.sources.video_file import VideoFileSource
from onboard.trackers.cpp_bytetrack import CppTracker

STAGES = ["preprocess", "inference", "postprocess", "track", "total"]

def summarize(records, stride):
    rows = [ ]
    det = [record for record in records if record["detected"]]
    for stage in STAGES:
        src = records if stage in ("track", "total") else det
        v = np.array([r[stage] for r in src]) if src else np.zeros(1)
        rows.append({"stride": stride, "stage": stage,
                     "mean_ms": v.mean(), "p95_ms": np.percentile(v, 95)})
    total = np.array([r["total"] for r in records])
    fps = 1000.0 / total.mean()
    tracks = np.mean([r["n_tracks"] for r in records])
    return rows, fps, tracks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--video", required=True)
    ap.add_argument("--strides", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--backend", choices=["auto", "onnx", "ncnn"], default="auto",
                    help="формат моделі; auto визначає його за шляхом")
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    detector = create_detector(args.model, args.key, args.backend,
                               imgsz=args.imgsz, threads=args.threads)

    # прогрів: перші запуски повільніші, їх не рахуємо
    first = next(VideoFileSource(args.video, max_frames=1).frames())
    for _ in range(args.warmup):
        detector.detect(first)

    all_rows = [ ]
    print(f"{'stride':>6} {'FPS':>7} {'infer ms':>9} {'track ms':>9} {'сер. треків':>12}")
    for stride in args.strides:
        frames = VideoFileSource(args.video, max_frames=args.max_frames).frames()
        recs = run_sync(frames, detector, CppTracker(), detect_every_n=stride)
        rows, fps, ntr = summarize(recs, stride)
        all_rows += rows
        d = {r["stage"]: r for r in rows }
        print(f"{stride:>6} {fps:>7.1f} {d['inference']['mean_ms']:>9.1f} "
              f"{d['track']['mean_ms']:>9.3f} {ntr:>12.1f}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stride", "stage", "mean_ms", "p95_ms"])
        w.writeheader()
        w.writerows(all_rows)
    print("Збережено: ", args.out)

if __name__ == "__main__":
    main()