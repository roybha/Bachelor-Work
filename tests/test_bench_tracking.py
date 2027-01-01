"""Тести порівняння режимів пайплайна (benchmarks/bench_tracking.py) на підставному детекторі."""

import csv
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.bench_tracking import (COLUMNS, format_table, parse_config, run_benchmark,
                                       run_config, save_csv)
from onboard.trackers.cpp_bytetrack import CppTracker
N_FRAMES = 40

def make_frames():
    """Кадри 20x20; значення першого пікселя дорівнює номеру кадру."""
    return (np.full((20, 20, 3), i, dtype=np.uint8) for i in range(N_FRAMES))

class MovingObjectDetector:
    """Підставний детектор: один об'єкт рухається праворуч на 5 пікселів за кадр. Номер кадру береться з пікселя."""
    def detect(self, frame):
        i = int(frame[0, 0, 0])
        x = 20 + 5 * i
        dets = np.array([[x, 50, x + 40, 90, 0.9, 1]], dtype=np.float32)
        return dets, {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1}

def test_parse_config():
    assert parse_config("sync-1") == ("sync", 1, True)
    assert parse_config("sync-4") == ("sync", 4, True)
    assert parse_config("async") == ("async", 1, True)
    assert parse_config("async-nocomp") == ("async", 1, False)
    for bad in ("sync", "sync-0", "sync-x", "parallel"):
        with pytest.raises(ValueError, match="режим"):
            parse_config(bad)

def test_sync_run_calls_detector_on_every_nth_frame():
    records, wall = run_config("sync-4", make_frames(), MovingObjectDetector(), CppTracker())
    assert len(records) == N_FRAMES and wall > 0
    assert [r["frame"] for r in records if r["detected"]] == list(range(0, N_FRAMES, 4))

def test_reference_row_matches_itself_perfectly():
    rows = run_benchmark(["sync-1"], make_frames, MovingObjectDetector(), CppTracker, warmup=1)
    r = rows[0]
    assert r["config"] == "sync-1" and r["frames"] == N_FRAMES and r["detections"] == N_FRAMES
    assert r["unique_ids"] == 1 and r["fragmented_percent"] == 0.0
    assert r["mean_iou"] == 1.0 and r["recall"] == 1.0 and r["id_switches"] == 0

def test_skipping_frames_keeps_the_track_and_follows_reference_closely():
    rows = run_benchmark(["sync-1", "sync-2", "sync-4"], make_frames, MovingObjectDetector(),
                         CppTracker, warmup=1)
    assert [r["config"] for r in rows] == ["sync-1", "sync-2", "sync-4"]
    for r in rows[1:]:
        assert r["unique_ids"] == 1                      # об'єкт рухається рівномірно, трекер його не губить
        assert r["recall"] > 0.9 and r["mean_iou"] > 0.7
    assert rows[1]["detections"] == N_FRAMES // 2 and rows[2]["detections"] == N_FRAMES // 4

def test_async_modes_run_and_report_lag():
    rows = run_benchmark(["sync-1", "async", "async-nocomp"], make_frames, MovingObjectDetector(),
                         CppTracker, fps=200, warmup=1)
    assert [r["config"] for r in rows] == ["sync-1", "async", "async-nocomp"]
    for r in rows[1:]:
        assert r["frames"] == N_FRAMES and r["detections"] >= 1
        assert r["lag_mean"] >= 0 and 0 <= r["recall"] <= 1

def test_bad_config_name_fails_before_any_work():
    class NeverCalled:
        def detect(self, frame):
            raise AssertionError("детектор не мав запускатися")
    with pytest.raises(ValueError, match="режим"):
        run_benchmark(["sync-1", "oops"], make_frames, NeverCalled(), CppTracker)

def test_table_and_csv(tmp_path):
    rows = run_benchmark(["sync-1", "sync-2"], make_frames, MovingObjectDetector(), CppTracker,
                         warmup=1)
    table = format_table(rows)
    assert "sync-1" in table and "sync-2" in table and "recall" in table
    out = tmp_path / "t.csv"
    save_csv(rows, out)
    with open(out, encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0].keys()) == COLUMNS and len(read) == 2
