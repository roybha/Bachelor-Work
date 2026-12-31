"""Тести оцінки точності (benchmarks/eval_accuracy.py) на детекторах-заглушках і малому датасеті."""

import csv
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.eval_accuracy import (COLUMNS, evaluate, format_per_class, format_sweep,
                                      format_table, run_evaluation, save_csv, save_sweep_csv,
                                      sweep_thresholds)
from benchmarks.eval_metrics import recommend_threshold, threshold_sweep
from benchmarks.eval_dataset import iter_samples, list_images, load_data_yaml

NAMES = ["Artillery", "Helicopter", "Tank", "Truck"]


def make_dataset(tmp_path):
    """Три зображення 200x100 із розміткою: два об'єкти, один об'єкт, порожнє."""
    for name in "abc":
        p = tmp_path / "images/val" / f"{name}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", np.full((100, 200, 3), 80, np.uint8))[1].tofile(str(p))
    (tmp_path / "labels/val").mkdir(parents=True)
    (tmp_path / "labels/val/a.txt").write_text("0 0.5 0.5 0.5 0.5\n3 0.2 0.5 0.1 0.2\n")
    (tmp_path / "labels/val/b.txt").write_text("2 0.5 0.5 0.4 0.4\n")
    (tmp_path / "data.yaml").write_text("path: .\nval: images/val\nnames: [Artillery, Helicopter, Tank, Truck]\n")
    data = load_data_yaml(tmp_path / "data.yaml")
    return data, list_images(data, "val")


class OracleDetector:
    """Видає рівно ту розмітку, яку має знайти (ідеальний детектор). Розмітку бере з файлів."""
    def __init__(self, images, shift=0.0, drop_class=None, noise=False):
        from benchmarks.eval_dataset import label_path, read_labels
        self.truth = {}
        for p in images:
            gt = read_labels(label_path(p), 200, 100)
            self.truth[len(self.truth)] = gt
        self.i = -1
        self.shift, self.drop_class, self.noise = shift, drop_class, noise

    def detect(self, frame):
        self.i = (self.i + 1) % len(self.truth)
        gt = self.truth[self.i]
        rows = [[x1 + self.shift, y1, x2 + self.shift, y2, 0.9, c] for c, x1, y1, x2, y2 in gt
                if c != self.drop_class]
        if self.noise:                           # слабка хибна детекція на кожному зображенні
            rows.append([0, 0, 5, 5, 0.01, 1])
        dets = np.array(rows, dtype=np.float32).reshape(-1, 6)
        return dets, {"preprocess": 0.0, "inference": 2.0, "postprocess": 0.0}


def test_perfect_detector_gets_full_score(tmp_path):
    data, images = make_dataset(tmp_path)
    metrics, _, infer = evaluate(OracleDetector(images), iter_samples(images, 4), 4)
    assert metrics["map50"] == pytest.approx(0.995) and metrics["map"] == pytest.approx(0.995)
    assert metrics["images"] == 3 and metrics["objects"] == 3
    assert infer == 2.0


def test_missed_class_lowers_map(tmp_path):
    data, images = make_dataset(tmp_path)
    metrics, _, _ = evaluate(OracleDetector(images, drop_class=3), iter_samples(images, 4), 4)
    assert metrics["per_class"][3]["ap50"] == 0.0
    assert metrics["map50"] == pytest.approx(0.995 * 2 / 3)


def test_shifted_boxes_pass_loose_but_not_strict_iou(tmp_path):
    data, images = make_dataset(tmp_path)
    metrics, _, _ = evaluate(OracleDetector(images, shift=3), iter_samples(images, 4), 4)
    assert metrics["map50"] == pytest.approx(0.995)
    assert metrics["map"] < metrics["map50"]


def test_detections_over_limit_keep_the_most_confident(tmp_path):
    data, images = make_dataset(tmp_path)

    class Many:
        def detect(self, frame):
            rows = [[0, 0, 5, 5, 0.1 + i * 1e-4, 1] for i in range(500)]
            return np.array(rows, np.float32), {"inference": 1.0}
    _, acc, _ = evaluate(Many(), iter_samples(images, 4), 4, max_det=300)
    tp, conf, _, _ = acc.arrays()
    assert len(conf) == 3 * 300
    assert conf.min() > 0.1 + 199 * 1e-4 - 1e-9          # слабкі відкинуто


def test_run_evaluation_uses_first_model_as_reference(tmp_path):
    data, images = make_dataset(tmp_path)
    (tmp_path / "m1.onnx").write_bytes(b"x" * 1000)
    (tmp_path / "m2.onnx").write_bytes(b"x" * 500)
    detectors = {"m1.onnx": OracleDetector(images), "m2.onnx": OracleDetector(images, drop_class=3)}
    rows, results, _ = run_evaluation([tmp_path / "m1.onnx", tmp_path / "m2.onnx"], images, NAMES,
                                      lambda path, key: detectors[Path(path).name], warmup=0)
    assert [r["model"] for r in rows] == ["m1.onnx", "m2.onnx"]
    assert rows[0]["delta_map50"] == 0.0
    assert rows[1]["delta_map50"] == pytest.approx(-0.995 / 3, abs=1e-3)
    assert rows[0]["size_mb"] == pytest.approx(0.0010, abs=1e-3)
    assert len(results) == 2


def test_tables_and_csv(tmp_path):
    data, images = make_dataset(tmp_path)
    (tmp_path / "m.onnx").write_bytes(b"x" * 10)
    rows, results, _ = run_evaluation([tmp_path / "m.onnx"], images, NAMES,
                                      lambda p, k: OracleDetector(images), warmup=0)
    table = format_table(rows)
    assert "m.onnx" in table and "mAP50" in table and "0.995" in table
    per_class = format_per_class(results, NAMES)
    assert "Artillery" in per_class and "Truck" in per_class and "Helicopter" not in per_class
    out = tmp_path / "acc.csv"
    save_csv(rows, out)
    with open(out, encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0].keys()) == COLUMNS and float(read[0]["map50"]) == pytest.approx(0.995)


def test_sweep_thresholds_list():
    t = sweep_thresholds()
    assert t[0] == 0.05 and t[-1] == 0.9 and len(t) == 18


def test_sweep_on_oracle_with_noise_picks_threshold_above_noise(tmp_path):
    data, images = make_dataset(tmp_path)
    _, acc, _ = evaluate(OracleDetector(images, noise=True), iter_samples(images, 4), 4)
    sweep = threshold_sweep(*acc.arrays(), sweep_thresholds())
    assert sweep[0]["fp"] == 0                   # хибні детекції мають впевненість 0.01, нижче першого порога
    sweep = threshold_sweep(*acc.arrays(), [0.0, 0.5])
    assert sweep[0]["fp"] == 3 and sweep[0]["precision"] == pytest.approx(0.5)
    assert sweep[1]["fp"] == 0 and sweep[1]["recall"] == pytest.approx(1.0)
    assert recommend_threshold(sweep)["conf"] == 0.5


def test_save_sweep_csv_and_format(tmp_path):
    rows = [{"conf": 0.1, "tp": 3, "fp": 1, "fn": 0, "precision": 0.75, "recall": 1.0, "f1": 0.857},
            {"conf": 0.5, "tp": 2, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.667, "f1": 0.8}]
    text = format_sweep("m.onnx", rows, rows[0])
    assert "m.onnx" in text and "рекомендовано conf=0.10" in text and "*" in text
    out = tmp_path / "s.csv"
    save_sweep_csv([("m.onnx", rows)], out)
    with open(out, encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert "Жоден поріг" in format_sweep("m", rows, None, 0.99)
