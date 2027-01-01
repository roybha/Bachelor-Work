"""
Python-версія трекера (tools/py_bytetrack.py) має давати ті самі результати, що й C++ модуль.

Перевіряється на синтетичних сценах із пропусками, шумом і хибними спрацюваннями
(сцени беруться з tools/synthetic_eval.py), а також окремо угорський алгоритм.
"""
import os
import sys
import numpy as np
import pytest
from helpers import dets, run_all
import mytracker
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from py_bytetrack import PyTracker, solve_assignment   # noqa: E402
from synthetic_eval import fake_detector, make_scene     # noqa: E402

def run_both(n_obj, n_frames, seed, skip_every=None, assign="own"):
    """Подає обом трекерам однакові кадри. Повертає списки виходів (C++, Python)."""
    truth, hidden, rng = make_scene(n_obj, n_frames, seed)
    cpp, py = mytracker.Tracker(), PyTracker(assign=assign)
    out_cpp, out_py = [], []
    for f in range(n_frames):
        d = fake_detector(truth[f], hidden[f], rng)
        if skip_every and f % skip_every != 0:
            out_cpp.append(cpp.predict())
            out_py.append(py.predict())
        else:
            out_cpp.append(cpp.update(d))
            out_py.append(py.update(d))
    return out_cpp, out_py

def assert_same(out_cpp, out_py):
    for f, (a, b) in enumerate(zip(out_cpp, out_py)):
        assert a.shape == b.shape, f"кадр {f}: {a.shape} != {b.shape}"
        if len(a):
            assert a[:, 0].tolist() == b[:, 0].tolist(), f"кадр {f}: різні ID"
            assert np.abs(a - b).max() < 1e-3, f"кадр {f}: рамки відрізняються"

def test_same_tracks_every_frame_detection():
    for seed in (0, 1):
        assert_same(*run_both(n_obj=10, n_frames=200, seed=seed))

def test_same_tracks_with_skipped_frames():
    for skip in (2, 4):
        assert_same(*run_both(n_obj=8, n_frames=200, seed=3, skip_every=skip))

def test_same_tracks_with_many_objects():
    assert_same(*run_both(n_obj=40, n_frames=100, seed=5))

def test_own_hungarian_matches_cpp_assignment():
    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (3, 5), (5, 3), (6, 6), (1, 4), (4, 1)]:
        for _ in range(20):
            cost = rng.random((n, m)).tolist()
            for limit in (0.3, 0.8, 1.0):
                assert solve_assignment(cost, limit) == list(mytracker.solve_assignment(cost, limit))

def test_empty_inputs():
    assert solve_assignment([], 0.5) == []
    assert solve_assignment([[], []], 0.5) == [-1, -1]
    tracker = PyTracker()
    assert tracker.update(dets([])).shape == (0, 7)
    assert tracker.predict().shape == (0, 7)

def test_python_copy_is_independent_and_reset_restarts_ids():
    tracker = PyTracker()
    for x in range(5):
        tracker.update(dets([(100 + 6 * x, 100, 150 + 6 * x, 140, 0.9, 0)]))
    clone = tracker.copy()
    for _ in range(10):
        clone.predict()
    assert len(tracker.predict()) == 1
    tracker.reset()
    assert tracker.update(dets([(10, 10, 60, 50, 0.9, 0)]))[0, 0] == 1

def test_scipy_assignment_gives_same_tracks_on_clean_scene():
    pytest.importorskip("scipy")
    out_cpp, out_py = run_both(n_obj=6, n_frames=100, seed=7, assign="scipy")
    ids_cpp = [sorted(a[:, 0].tolist()) for a in out_cpp]
    ids_py = [sorted(b[:, 0].tolist()) for b in out_py]
    assert ids_cpp == ids_py

def test_invalid_assign_method():
    with pytest.raises(ValueError):
        PyTracker(assign="magic")

if __name__ == "__main__":
    run_all(globals())
