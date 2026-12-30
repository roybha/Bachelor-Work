"""
Тести таблиці порівняння моделей (benchmarks/bench_models.py) на підставних детекторах.
"""

import csv
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.bench_models import (COLUMNS, benchmark_model, format_table, make_row,
                                     model_size_mb, run_benchmark, save_csv)

class FakeDetector:
    """Повертає одну рамку; час етапів і зсув рамки задаються параметрами."""

    def __init__(self, inference=10.0, shift=0.0, score=0.9):
        self.inference, self.shift, self.score = inference, shift, score
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        d = np.array([[10 + self.shift, 10, 50 + self.shift, 50, self.score, 1]], dtype=np.float32)
        return d, {"preprocess": 2.0, "inference": self.inference, "postprocess": 1.0}

def frames(n=5):
    return [np.zeros((8, 8, 3), np.uint8) for _ in range(n)]

def test_benchmark_model_warms_up_and_collects_all_stages():
    det = FakeDetector()
    dets, timings = benchmark_model(det, frames(5), warmup=3)
    assert det.calls == 8 and len(dets) == 5
    assert set(timings) == {"preprocess", "inference", "postprocess"}
    assert timings["inference"] == [10.0] * 5

def test_reference_row_has_perfect_agreement():
    det = FakeDetector()
    dets, timings = benchmark_model(det, frames(), warmup=0)
    row = make_row("m.onnx", "onnx", 10.7, timings, dets, dets)
    assert row["recall"] == row["precision"] == 1.0 and row["mean_iou"] == 1.0
    assert row["total_ms"] == 13.0
    assert row["detector_fps"] == pytest.approx(1000 / 13, abs=0.1)

def test_shifted_model_has_lower_iou_and_distinct_timings():
    ref = benchmark_model(FakeDetector(inference=10), frames(), warmup=0)
    test = benchmark_model(FakeDetector(inference=5, shift=4.0), frames(), warmup=0)
    row = make_row("fast", "onnx", 3.0, test[1], test[0], ref[0])
    assert row["inference_ms"] == 5.0
    assert row["recall"] == 1.0                    # зсув 4 px: IoU = 36/44 близько 0.82, збіг є
    assert row["mean_iou"] < 1.0

def test_far_shifted_model_loses_the_match():
    ref = benchmark_model(FakeDetector(), frames(), warmup=0)
    test = benchmark_model(FakeDetector(shift=100.0), frames(), warmup=0)
    row = make_row("bad", "onnx", 1.0, test[1], test[0], ref[0])
    assert row["recall"] == 0.0 and row["precision"] == 0.0

def test_run_benchmark_uses_first_model_as_reference(tmp_path):
    detectors = {"a.onnx": FakeDetector(), "b.onnx": FakeDetector(shift=100.0)}
    for name in detectors:
        (tmp_path / name).write_bytes(b"x" * 1000)
    rows = run_benchmark([tmp_path / "a.onnx", tmp_path / "b.onnx"], frames(),
                         lambda path, key: detectors[Path(path).name], warmup=0)
    assert [r["model"] for r in rows] == ["a.onnx", "b.onnx"]
    assert rows[0]["recall"] == 1.0 and rows[1]["recall"] == 0.0
    assert rows[0]["backend"] == "fake"

def test_model_size_of_file_and_folder(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(b"x" * 2_000_000)
    assert model_size_mb(f) == pytest.approx(2.0)
    folder = tmp_path / "m_ncnn_model"
    folder.mkdir()
    (folder / "a.bin").write_bytes(b"x" * 1_000_000)
    (folder / "b.param").write_bytes(b"x" * 500_000)
    assert model_size_mb(folder) == pytest.approx(1.5)

def test_csv_and_table_have_all_rows(tmp_path):
    dets, timings = benchmark_model(FakeDetector(), frames(), warmup=0)
    rows = [make_row("m.onnx", "onnx", 1.0, timings, dets, dets),
            make_row("n", "ncnn", 2.0, timings, dets, dets)]
    path = tmp_path / "out.csv"
    save_csv(rows, path)
    read = list(csv.DictReader(open(path, encoding="utf-8")))
    assert list(read[0].keys()) == COLUMNS and len(read) == 2
    assert format_table(rows).count("\n") == 3          # заголовок, лінія, два рядки
