import sys
import numpy as np
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.trackers.cpp_bytetrack import CppTracker
from onboard.trackers.delay_compensator import DelayCompensator

OBJECT_VELOCITY = 6.0
FRAME_WIDTH = 60.0
LAG = 4

def x_at(k):
    return 100.0 + OBJECT_VELOCITY * k

def det_at(k):
    x = x_at(k)
    return np.array([[x, 100, x + FRAME_WIDTH, 160, 0.9, 1]], dtype=np.float32)

def center_error(tracks, frame):
    """Похибка положення центру першого треку відносно справжнього положення."""
    assert len(tracks) >= 1, f"кадр {frame}: треків немає"
    cx = (tracks[0][1] + tracks[0][3]) / 2
    return abs(cx - (x_at(frame) + FRAME_WIDTH / 2))


def test_no_tracks_before_first_result():
    comp = DelayCompensator(CppTracker())
    assert len(comp.tracks_at(0)) == 0
    assert len(comp.tracks_at(7)) == 0

def test_first_result_shows_track_immediately():
    comp = DelayCompensator(CppTracker())
    comp.apply(0, det_at(0))
    assert len(comp.tracks_at(0)) == 1

def test_compensation_removes_lag_error():
    comp, naive = DelayCompensator(CppTracker()), CppTracker()
    err_comp, err_naive = [], []
    for i in range(80):
        if i >= LAG:
            comp.apply(i - LAG, det_at(i - LAG))
            tracks_naive = naive.update(det_at(i - LAG))   # без компенсації: старі рамки як свіжі
        else:
            tracks_naive = naive.predict()
        if i >= 30:                                         # час, щоб фільтр дізнався швидкість
            err_comp.append(center_error(comp.tracks_at(i), i))
            err_naive.append(center_error(tracks_naive, i))
    mean_comp, mean_naive = np.mean(err_comp), np.mean(err_naive)
    print(f"похибка, px: з компенсацією {mean_comp:.2f}, без {mean_naive:.2f}")
    assert mean_naive > 0.7 * OBJECT_VELOCITY * LAG           # без компенсації рамка відстає майже на LAG кадрів
    assert mean_comp < 0.1 * OBJECT_VELOCITY * LAG            # з компенсацією майже збігається
    assert mean_comp < mean_naive / 5

def test_irregular_arrival_keeps_single_id_and_small_error():
    # (кадр детекції, на якому кадрі головного циклу результат став доступним)
    arrivals = {}
    k = 0
    lags = [3, 5, 2, 4, 3, 6, 2, 3]
    n = 0
    while k < 70:
        arrivals.setdefault(k + lags[n % len(lags)], []).append(k)
        k += 1 + (n % 3)               # детектор встигає то кожен, то кожен 3-й кадр
        n += 1
    comp, ids, errors = DelayCompensator(CppTracker()), set(), []
    last_applied = -1
    for i in range(90):
        for k in sorted(arrivals.get(i, [])):
            if k > last_applied:       # результати застосовуються лише в порядку кадрів
                comp.apply(k, det_at(k))
                last_applied = k
        tracks = comp.tracks_at(i)
        ids.update(int(t[0]) for t in tracks)
        if i >= 35:
            errors.append(center_error(tracks, i))
    assert ids == {1}
    assert np.mean(errors) < 3.0

def test_showing_frames_does_not_change_base_tracker():
    a, b = DelayCompensator(CppTracker()), DelayCompensator(CppTracker())
    a.apply(0, det_at(0)); b.apply(0, det_at(0))
    for i in range(1, 6):
        a.tracks_at(i)                      # a показує проміжні кадри, b ні
    a.apply(6, det_at(6)); b.apply(6, det_at(6))
    assert a.tracks_at(9).tolist() == b.tracks_at(9).tolist()

def test_results_must_come_in_frame_order():
    comp = DelayCompensator(CppTracker())
    comp.apply(5, det_at(5))
    with pytest.raises(ValueError):
        comp.apply(3, det_at(3))
    with pytest.raises(ValueError):
        comp.apply(5, det_at(5))

def test_frames_to_show_must_not_go_back():
    comp = DelayCompensator(CppTracker())
    comp.apply(0, det_at(0))
    comp.tracks_at(5)
    with pytest.raises(ValueError):
        comp.tracks_at(3)

def test_reset_forgets_everything():
    comp = DelayCompensator(CppTracker())
    comp.apply(0, det_at(0))
    comp.reset()
    assert len(comp.tracks_at(0)) == 0
    comp.apply(0, det_at(0))
    assert int(comp.tracks_at(0)[0][0]) == 1      # нумерація почалась заново
