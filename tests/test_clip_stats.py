"""Тести статистики детекцій на відео (benchmarks/clip_stats.py)."""

import csv
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.clip_stats import (COLUMNS, collect, counts_by_threshold, format_report,
                                   save_csv, size_stats)

NAMES = ["Artillery", "Helicopter", "Tank", "Truck"]

def dets(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)

def sample_dets():
    # кадр 1: два об'єкти (Tank 0.9, Truck 0.3); кадр 2: порожній; кадр 3: Tank 0.6
    return [dets([0, 0, 50, 50, 0.9, 2], [0, 0, 10, 10, 0.3, 3]), dets(), dets([0, 0, 20, 20, 0.6, 2])]

def test_counts_per_threshold():
    rows = counts_by_threshold(sample_dets(), [0.1, 0.5, 0.95], NAMES)
    assert rows[0]["dets_per_frame"] == pytest.approx(1.0)               # 3 детекції на 3 кадри
    assert rows[0]["frames_with_dets_percent"] == pytest.approx(200 / 3)
    assert rows[0]["classes"] == {"Tank": 2, "Truck": 1}
    assert rows[1]["dets_per_frame"] == pytest.approx(2 / 3)
    assert rows[1]["mean_score"] == pytest.approx(0.75)
    assert rows[2]["dets_per_frame"] == 0 and rows[2]["classes"] == {}

def test_class_labels_fall_back_to_numbers_without_names():
    rows = counts_by_threshold(sample_dets(), [0.1])
    assert rows[0]["classes"] == {"2": 2, "3": 1}

def test_size_stats_in_percent_of_frame():
    # кадр 100x100 = 10000 пікселів: рамки 50x50 (25%), 20x20 (4%), 10x10 (1%, відкинута порогом 0.5)
    s = size_stats(sample_dets(), 10000, 0.5)
    assert s["count"] == 2 and s["median"] == pytest.approx(14.5)
    assert s["small_percent"] == 0.0
    s = size_stats(sample_dets(), 10000, 0.1)
    assert s["count"] == 3 and s["small_percent"] == pytest.approx(0.0)     # 1% не менше за 1%
    tiny = size_stats([dets([0, 0, 5, 5, 0.9, 0])], 10000, 0.5)
    assert tiny["small_percent"] == 100.0

def test_size_stats_without_detections():
    assert size_stats([dets()], 10000, 0.5)["count"] == 0
    assert size_stats([], None, 0.5)["count"] == 0

def test_collect_returns_area_of_last_frame():
    class Fake:
        def detect(self, frame):
            return dets([0, 0, 1, 1, 0.9, 0]), {}
    frames = [np.zeros((40, 60, 3), np.uint8)] * 2
    out, area = collect(Fake(), frames)
    assert len(out) == 2 and area == 2400

def test_report_and_csv(tmp_path):
    rows = counts_by_threshold(sample_dets(), [0.25, 0.5], NAMES)
    text = format_report("clip.mp4", rows, size_stats(sample_dets(), 10000, 0.25), 0.25)
    assert "clip.mp4" in text and "Tank: 2" in text and "54.25" in text
    assert "об'єктів не знайдено" in format_report("c", rows, size_stats([], None, 0.25), 0.25)
    out = tmp_path / "s.csv"
    save_csv([("clip.mp4", rows)], out)
    with open(out, encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0].keys()) == COLUMNS and len(read) == 2 and read[0]["classes"] == "Tank=2; Truck=1"
