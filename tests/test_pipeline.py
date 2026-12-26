"""
Тести циклу run_sync у зв'язці з CppTracker на фейковому детекторі.
Перевіряють частоту викликів детектора (detect_every_n) і збереження ID на пропущених кадрах.
"""

import sys
import pytest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.pipeline import run_sync, iter_sync
from onboard.trackers.cpp_bytetrack import CppTracker

class FakeDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        x = 100 + 5 * self.calls
        self.calls += 1
        d = np.array([[x, 100, x + 60, 160, 0.9, 2]], dtype=np.float32)
        return d, {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}

def frames(n):
    return (np.zeros((10,10,3),np.uint8) for _ in range(n))

def test_detector_called_every_n():
    for n in (1,2,4):
        det = FakeDetector()
        recs = run_sync(frames(20), det, CppTracker(), detect_every_n=n)
        assert len(recs) == 20
        assert det.calls == len(range(0, 20, n))
        assert [r["detected"] for r in recs] [:n] == [True] + [False] * (n - 1)

def test_tracker_keeps_one_id_on_skipped_frames():
    recs = run_sync(frames(20), FakeDetector(), CppTracker(), detect_every_n=4)
    ids = {int(t[0]) for r in recs for t in r["tracks"]}
    assert len(ids) == 1
    assert all(r["n_tracks"] == 1 for r in recs[1:])

def test_iter_sync_yields_frame_and_record_one_by_one():
    marked = [np.full((10, 10, 3), i, np.uint8) for i in range(6)]
    gen = iter_sync(iter(marked), FakeDetector(), CppTracker(), detect_every_n=2)
    frame, rec = next(gen)                  # перший кадр одразу, без обробки решти
    assert rec["frame"] == 0 and rec["detected"] and frame[0, 0, 0] == 0
    frame, rec = next(gen)
    assert rec["frame"] == 1 and not rec["detected"] and frame[0, 0, 0] == 1

def test_run_sync_is_wrapper_over_iter_sync():
    a = run_sync(frames(12), FakeDetector(), CppTracker(), detect_every_n=3)
    b = [r for _, r in iter_sync(frames(12), FakeDetector(), CppTracker(), detect_every_n=3)]
    assert [r["detected"] for r in a] == [r["detected"] for r in b]
    assert [r["n_tracks"] for r in a] == [r["n_tracks"] for r in b]

def test_record_has_lag_fields():
    recs = run_sync(frames(8), FakeDetector(), CppTracker(), detect_every_n=4)
    assert [r["det_frame"] for r in recs] == [0, -1, -1, -1, 4, -1, -1, -1]
    assert all(r["lag"] == 0 and r["age_ms"] == 0.0 for r in recs)

def test_invalid_detect_every_n():
    with pytest.raises(ValueError):
        run_sync(frames(3), FakeDetector(), CppTracker(), detect_every_n=0)

def test_cpp_tracker_wrapper_copy_is_independent():
    tracker = CppTracker()
    det = np.array([[10, 10, 60, 60, 0.9, 1]], dtype=np.float32)
    tracker.update(det)
    clone = tracker.copy()
    clone.update(np.array([[300, 300, 360, 360, 0.9, 1]], dtype=np.float32))
    assert len(tracker.predict()) == 1
