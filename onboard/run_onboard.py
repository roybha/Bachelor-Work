"""
Запуск обробки відео з командного рядка.

Спершу береться конфігураційний файл (за замовчуванням configs/default.yaml),
після чого значення з нього можна змінити параметрами командного рядка.

Приклади:
  python onboard/run_onboard.py
  python onboard/run_onboard.py --mode async --source clip2.mp4
  python onboard/run_onboard.py --mode sync --every 4 --no-video
  python onboard/run_onboard.py --mode async --no-compensate
  python onboard/run_onboard.py --conf 0.4 --iou 0.5
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import yaml

# Корінь репозиторію додається до шляхів пошуку модулів,
# щоб скрипт можна було запускати з будь-якої папки.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from onboard.detectors.factory import create_detector, detect_backend     # noqa: E402
from onboard.pipeline import iter_async, iter_sync                        # noqa: E402
from onboard.security.model_loader import NCNN_BIN, NCNN_PARAM            # noqa: E402
from onboard.sinks.local_benchmark import CsvSink, VideoSink, summarize   # noqa: E402
from onboard.sources.video_file import VideoFileSource                    # noqa: E402
from onboard.trackers.cpp_bytetrack import CppTracker

def load_config(path):
    """Читає конфігураційний файл у YAML форматі"""
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)

def parse_args(argv=None):
    """Розбирає параметри командного рядка. Усі вони еобов'язкові"""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--model")
    parser.add_argument("--key")
    parser.add_argument("--source", help="відеофайл")
    parser.add_argument("--mode", choices=["sync", "async"])
    parser.add_argument("--every", type=int, help="detect_every_n для режиму sync")
    parser.add_argument("--threads", type=int, help="потоки ONNX Runtime")
    parser.add_argument("--conf", type=float, help="мінімальна впевненість детекції (0..1)")
    parser.add_argument("--iou", type=float, help="поріг NMS для видалення дубльованих рамок (0..1)")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--out-dir")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-pace", action="store_true", help="async без пауз між кадрами")
    parser.add_argument("--no-compensate", action="store_true",
        help="async без компенсації запізнення детектора"
    )
    return parser.parse_args(argv)

def apply_overrides(cfg, args):
    """Замінює значення з файлу тими, що передано в командному рядку"""
    # Для чисел перевірка йде через "is not None", щоб значення 0
    # не вважалося відсутнім і потрапляло до перевірки check_config
    if args.model:
        cfg["model"]["path"] = args.model
    if args.key:
        cfg["model"]["key"] = args.key
    if args.threads is not None:
        cfg["model"]["threads"] = args.threads
    if args.conf is not None:
        cfg["model"]["conf"] = args.conf
    if args.iou is not None:
        cfg["model"]["iou"] = args.iou
    if args.source:
        cfg["source"]["path"] = args.source
    if args.max_frames is not None:
        cfg["source"]["max_frames"] = args.max_frames
    if args.mode:
        cfg["pipeline"]["mode"] = args.mode
    if args.every is not None:
        cfg["pipeline"]["detect_every_n"] = args.every
    if args.no_pace:
        cfg["pipeline"]["pace"] = False
    if args.no_compensate:
        cfg["pipeline"]["compensate"] = False
    if args.out_dir:
        cfg["output"]["dir"] = args.out_dir
    if args.no_csv:
        cfg["output"]["csv"] = False
    if args.no_video:
        cfg["output"]["video"] = False
    return cfg

def check_config(cfg, check_files=True):
    """
    Перевіряє параметри запуску.

        Усі знайдені помилки збираються в один список, щоб їх можна було
        виправити за один раз. Якщо помилки є, викликається ValueError.
        Перевірку наявності файлів можна вимкнути (check_files=False), це потрібно в тестах.
    """

    problems = [ ]
    pipeline, model, tracker = cfg["pipeline"], cfg["model"], cfg["tracker"]
    if pipeline["mode"] not in ("sync", "async"):
        problems.append(f"pipeline.mode має бути sync або async, а не {pipeline['mode']!r}")
    if pipeline["mode"] == "sync" and not (isinstance(pipeline["detect_every_n"], int)
                                       and pipeline["detect_every_n"] >= 1):
        problems.append("pipeline.detect_every_n має бути цілим числом не меншим за 1")
    if not 0 <= tracker["low_thresh"] < tracker["high_thresh"] <= 1:
        problems.append("tracker: має виконуватися 0 <= low_thresh < high_thresh <= 1")
    if not 0 < tracker["match_dist"] <= 1:
        problems.append("tracker.match_dist має бути в межах (0, 1]")
    if tracker["buffer"] < 0:
        problems.append("tracker.buffer не може бути від'ємним")
    if not 0 <= model["conf"] <= 1 or not 0 <= model["iou"] <= 1:
        problems.append("model.conf і model.iou мають бути в межах [0, 1]")
    if model["threads"] < 1:
        problems.append("model.threads має бути не меншим за 1")
    path = Path(model["path"])
    if not check_files or path.exists():       # якщо шляху немає, про це скаже перевірка файлів нижче
        try:
            detect_backend(model["path"], model.get("backend", "auto"))
        except ValueError as error:
            problems.append(str(error))
    if check_files:
        key_ok = Path(model.get("key") or "").is_file()
        if not path.exists():
            problems.append(f"файл моделі не знайдено: {model['path']}")
        elif path.is_dir():
            absent = [n for n in (NCNN_PARAM, NCNN_BIN)
                      if not (path / n).is_file() and not (path / (n + ".enc")).is_file()]
            encrypted = [n for n in (NCNN_PARAM, NCNN_BIN) if not (path / n).is_file()]
            if absent:
                problems.append(f"у папці моделі NCNN немає файлів: {', '.join(absent)}")
            elif encrypted and not key_ok:
                problems.append(f"для зашифрованої моделі NCNN потрібен файл ключа, не знайдено: {model.get('key')}")
        elif str(model["path"]).endswith(".enc") and not key_ok:
            problems.append(f"для .enc потрібен файл ключа, не знайдено: {model.get('key')}")
        if not Path(cfg["source"]["path"]).is_file():
            problems.append(f"відео не знайдено: {cfg['source']['path']}")
    if problems:
        raise ValueError("Помилки в параметрах запуску:\n  - " + "\n  - ".join(problems))

def build_detector(cfg):
    """Завантажує модель і створює детектор (ONNX або NCNN, залежно від формату моделі)."""
    m = cfg["model"]
    # Зашифрована модель розшифровується лише в оперативній пам'яті, на диск вона не записується.
    detector = create_detector(m["path"], m.get("key"), m.get("backend", "auto"),
                               imgsz=m["imgsz"], conf=m["conf"], iou=m["iou"],
                               threads=m["threads"])
    # Кілька пробних запусків на порожньому кадрі. Перший запуск моделі завжди
    # повільніший за наступні, і без цього він спотворив би виміряний час.
    blank = np.zeros((m["imgsz"], m["imgsz"], 3), np.uint8)
    for _ in range(m.get("warmup", 0)):
        detector.detect(blank)
    return detector

def class_names(detector, fallback):
    """Повертає назви класів.

    Спочатку вони беруться з самої моделі (метадані ONNX або metadata.yaml для NCNN),
    а якщо там їх немає, використовується список із конфігурації.
    """
    names = getattr(detector, "names", None)
    return list(names) if names else list(fallback)

def format_summary(s):
    """Формує підсумок запуску у вигляді тексту для виводу в консоль."""
    lines = [
        f"Кадрів: {s['frames']}, результатів детектора: {s['detections']}, FPS: {s['fps']:.1f}",
        f"  preprocess:  {s['preprocess_ms_mean']:.1f} мс (p95 {s['preprocess_ms_p95']:.1f})",
        f"  inference:   {s['inference_ms_mean']:.1f} мс (p95 {s['inference_ms_p95']:.1f})",
        f"  postprocess: {s['postprocess_ms_mean']:.1f} мс (p95 {s['postprocess_ms_p95']:.1f})",
        f"  track:       {s['track_ms_mean']:.3f} мс (p95 {s['track_ms_p95']:.3f})",
        f"  кадр у циклі: {s['total_ms_mean']:.1f} мс (p95 {s['total_ms_p95']:.1f})",
    ]
    if s.get("detections_per_second"):
        lines.append(f"Детекцій за секунду: {s['detections_per_second']:.1f}")
    lines.append(f"Запізнення результату: {s['lag_frames_mean']:.1f} кадрів "
                 f"({s['age_ms_mean']:.0f} мс)")
    lines.append(f"Треків на кадр: {s['tracks_mean']:.1f}, унікальних ID: {s['unique_ids']}")
    return "\n".join(lines)

def run(cfg, detector=None, tracker=None):
    """Обробляє відео за конфігурацією.

    Детектор і трекер можна передати ззовні (так роблять тести з підставними
    об'єктами), інакше вони створюються за параметрами з конфігурації.
    Повертає підсумок, список записів по кадрах і шляхи до створених файлів.
    """
    detector = detector or build_detector(cfg)
    tracker = tracker or CppTracker(**cfg["tracker"])
    source = VideoFileSource(cfg["source"]["path"], max_frames=cfg["source"].get("max_frames"))
    names = class_names(detector, cfg.get("classes", []))

    # Вибір режиму. Позначка tag потрапляє в назви вихідних файлів,
    # тому результати різних режимів не перезаписують один одного.
    pipe = cfg["pipeline"]
    mode, every = pipe["mode"], pipe["detect_every_n"]
    if mode == "sync":
        stream = iter_sync(source.frames(), detector, tracker, every)
        tag = f"sync_n{every}"
    elif mode == "async":
        compensate = pipe.get("compensate", True)
        fps = source.fps if pipe.get("pace", True) else None
        stream = iter_async(source.frames(), detector, tracker, fps=fps, compensate=compensate)
        tag = "async" if compensate else "async_nocomp"
    else:
        raise ValueError(f"Невідомий режим: {mode}")

    # Підготовка файлів для запису результатів.
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"{Path(cfg['source']['path']).stem}_{tag}"
    sinks, files = [], {}
    if cfg["output"].get("csv", True):
        files["csv"] = str(base) + ".csv"
        sinks.append(CsvSink(files["csv"]))
    if cfg["output"].get("video", True):
        files["video"] = str(base) + ".mp4"
        sinks.append(VideoSink(files["video"], source.fps, names))

    # Основний цикл. Блок finally гарантує, що файли будуть закриті,
    # навіть якщо обробка зупиниться через помилку.
    records = []
    t0 = time.perf_counter()
    try:
        for frame, record in stream:
            records.append(record)
            for sink in sinks:
                sink.write(frame, record)
    finally:
        for sink in sinks:
            sink.close()
    wall = time.perf_counter() - t0   # загальний час обробки, використовується для розрахунку FPS

    # Підсумок зберігається у JSON разом із параметрами запуску,
    # щоб за файлом результатів було видно, як саме він отриманий.
    summary = summarize(records, wall_seconds=wall)
    summary.update({"mode": mode, "detect_every_n": every if mode == "sync" else None,
                    "compensate": pipe.get("compensate", True) if mode == "async" else None,
                    "source_fps": source.fps, "source": str(cfg["source"]["path"]),
                    "model": str(cfg["model"]["path"])})
    files["summary"] = str(base) + "_summary.json"
    with open(files["summary"], "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, records, files

def main(argv=None):
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args)
    try:
        check_config(cfg)
    except ValueError as error:
        sys.exit(str(error))   # виводить список помилок і завершує програму
    summary, _, files = run(cfg)
    print(format_summary(summary))
    for kind, path in files.items():
        print(f"{kind}: {path}")

if __name__ == "__main__":
    main()