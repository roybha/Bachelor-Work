"""
Тести циклу run_sync у зв'язці з CppTracker на фейковому детекторі.
Перевіряють частоту викликів детектора (detect_every_n) і збереження ID на пропущених кадрах.
"""

import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.pipeline import run_sync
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