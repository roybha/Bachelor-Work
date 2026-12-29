"""
Тести інструмента порівняння моделей (benchmarks/compare_models.py).
Детектори підставні, тому модель не потрібна.
"""

import sys
import numpy as np
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.compare_models import collect, compare, iou_matrix, match_frame

def dets(*rows):
    return np.array(rows, dtype=np.float32).reshape(-1, 6)

#  iou_matrix
def test_iou_matrix_identical_disjoint_and_half():
    a = dets([0, 0, 10, 10, 0.9, 0])
    b = dets([0, 0, 10, 10, 0.9, 0], [20, 20, 30, 30, 0.9, 0], [5, 0, 15, 10, 0.9, 0])
    m = iou_matrix(a, b)
    assert m.shape == (1, 3)
    assert m[0, 0] == pytest.approx(1.0)
    assert m[0, 1] == 0.0
    assert m[0, 2] == pytest.approx(50 / 150)      # перекриття 5x10 при об'єднанні 150

def test_iou_matrix_with_empty_input():
    assert iou_matrix(dets(), dets([0, 0, 1, 1, 1, 0])).shape == (0, 1)
    assert iou_matrix(dets([0, 0, 1, 1, 1, 0]), dets()).shape == (1, 0)

#  match_frame
def test_match_requires_same_class():
    ref = dets([0, 0, 10, 10, 0.9, 1])
    assert match_frame(ref, dets([0, 0, 10, 10, 0.9, 2])) == []
    assert len(match_frame(ref, dets([0, 0, 10, 10, 0.9, 1]))) == 1

def test_match_respects_iou_threshold():
    ref = dets([0, 0, 10, 10, 0.9, 0])
    test = dets([6, 0, 16, 10, 0.9, 0])             # IoU = 40/160 = 0.25
    assert match_frame(ref, test, iou_thr=0.5) == []
    assert len(match_frame(ref, test, iou_thr=0.2)) == 1

def test_each_detection_is_used_once_and_best_pair_wins():
    ref = dets([0, 0, 10, 10, 0.9, 0], [1, 0, 11, 10, 0.8, 0])
    test = dets([0, 0, 10, 10, 0.9, 0])             # одна детекція на дві рамки еталона
    pairs = match_frame(ref, test)
    assert len(pairs) == 1
    assert pairs[0][0] == 0 and pairs[0][2] == pytest.approx(1.0)

def test_match_with_empty_sides():
    assert match_frame(dets(), dets([0, 0, 1, 1, 1, 0])) == []
    assert match_frame(dets([0, 0, 1, 1, 1, 0]), dets()) == []

#  compare
def test_compare_identical_results_give_perfect_scores():
    frame = dets([0, 0, 10, 10, 0.9, 0], [20, 20, 40, 40, 0.7, 2])
    r = compare([frame, frame], [frame.copy(), frame.copy()])
    assert r["recall"] == 1.0 and r["precision"] == 1.0
    assert r["mean_iou"] == pytest.approx(1.0)
    assert r["mean_dscore"] == pytest.approx(0.0)
    assert r["frames"] == 2 and r["matched"] == 4

def test_compare_counts_missed_and_extra_detections():
    ref = [dets([0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.8, 1])]
    test = [dets([0, 0, 10, 10, 0.8, 0], [100, 100, 110, 110, 0.6, 3])]   # одну знайдено, одну пропущено, одна зайва
    r = compare(ref, test)
    assert r["matched"] == 1
    assert r["recall"] == pytest.approx(0.5)
    assert r["precision"] == pytest.approx(0.5)
    assert r["mean_dscore"] == pytest.approx(0.1, abs=1e-6)

def test_compare_empty_references_give_nan():
    r = compare([dets()], [dets()])
    assert np.isnan(r["recall"]) and np.isnan(r["precision"]) and np.isnan(r["mean_iou"])

def test_compare_rejects_different_lengths():
    with pytest.raises(ValueError):
        compare([dets()], [dets(), dets()])

# collect
class CountingDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return dets([0, 0, 1, 1, 1, 0]), {"preprocess": 0.0, "inference": 2.5, "postprocess": 0.0}

def test_collect_runs_warmup_but_returns_only_frames():
    det = CountingDetector()
    frames = [np.zeros((4, 4, 3), np.uint8) for _ in range(5)]
    out, times = collect(det, frames, warmup=3)
    assert det.calls == 8
    assert len(out) == 5 and times == [2.5] * 5
