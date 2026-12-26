import sys
import threading
import time
import numpy as np
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.pipeline import iter_async, run_async
from onboard.trackers.cpp_bytetrack import CppTracker

NO_TIMINGS = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}

class SlowDetector:
    """Нерухомий об'єкт, кожне виконання триває delay секунд"""
    def __init__(self, delay):
        self.delay = delay
        self.calls = 0

    def detect(self, frame):
        time.sleep(self.delay)
        self.calls += 1
        dets = np.array([[100, 100, 160, 160, 0.9, 1]], dtype=np.float32)
        return dets, dict(NO_TIMINGS, inference=self.delay * 1e3)

class MovingObjectDetector:
    """Об'єкт їде вправо; положення беремо з номера кадру, який записано в пікселі кадру."""
    VELOCITY = 5.0

    def __init__(self, delay):
        self.delay = delay

    def detect(self, frame):
        k = int(frame[0,0,0])
        time.sleep(self.delay)
        x = 100 + self.VELOCITY * k
        return np.array([[x,100,x+60, 160, 0.9, 1]], dtype=np.float32), dict(NO_TIMINGS)

class BrokenDetector:
    def detect(self, frame):
        raise ValueError("збій детектора")

class TrackerWithoutCopy:
    def update(self, dets): return np.zeros((0,7), np.float32)
    def predict(self): return np.zeros((0,7), np.float32)

def source(n, dt=0.005):
    """Джерело кадрів, яке віддає кадр кожні dt секунд."""
    for _ in range(n):
        time.sleep(dt)
        yield np.zeros((10, 10, 3), np.uint8)

def numbered_source(n, dt=0.01):
    """Кадр і заповнений числом і"""
    for i in range(n):
        time.sleep(dt)
        yield np.full((10,10,3), i, np.uint8)

def worker_alive():
    return any(t.name == "detector-worker" and t.is_alive() for t in threading.enumerate())

def test_every_frame_gets_a_record_in_order():
    recs = run_async(source(20), SlowDetector(0.03), CppTracker())
    assert [r["frame"] for r in recs] == list(range(20))

def test_slow_detector_does_not_block_main_loop():
    det = SlowDetector(0.05)
    t0 = time.perf_counter()
    recs = run_async(source(30, dt=0), det, CppTracker(), fps=100)  # 30 кадрів = 0.3 с
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.9  # синхронно було б більше 30 * 0.05 = 1.5 с
    assert 2 <= det.calls < 30  # детектор встигає лише частину кадрів
    assert max(r["total"] for r in recs) < 40  # у циклі немає очікування детектора (мс)

def test_record_fields_of_delayed_result():
    recs = run_async(source(30, dt=0.01), SlowDetector(0.04), CppTracker())
    detected = [r for r in recs if r["detected"]]
    assert detected
    for r in detected:
        assert r["det_frame"] >= 0 and r["lag"] == r["frame"] - r["det_frame"] >= 1
        assert r["age_ms"] > 0 and r["inference"] > 0
    for r in recs:
        if not r["detected"]:
            assert r["det_frame"] == -1 and r["lag"] == 0 and r["age_ms"] == 0.0

def test_track_appears_with_first_result_and_persists():
    recs = run_async(source(40, dt=0.01), SlowDetector(0.04), CppTracker())
    first_result = next(i for i, r in enumerate(recs) if r["detected"])
    assert all(r["n_tracks"] == 0 for r in recs[:first_result])
    assert all(r["n_tracks"] == 1 for r in recs[first_result:])  # далі трек живе й між результатами
    assert {int(t[0]) for r in recs for t in r["tracks"]} == {1}

def test_compensation_makes_boxes_follow_the_object():
    errors = {}
    for compensate in (True, False):
        recs = run_async(numbered_source(70), MovingObjectDetector(0.05), CppTracker(),
                         compensate=compensate)
        errs = []
        for r in recs[30:]:
            cx = (r["tracks"][0][1] + r["tracks"][0][3]) / 2
            errs.append(abs(cx - (100 + MovingObjectDetector.VELOCITY * r["frame"] + 30)))
        errors[compensate] = np.mean(errs)
    print(f"похибка, px: з компенсацією {errors[True]:.1f}, без {errors[False]:.1f}")
    assert errors[True] < 8
    assert errors[False] > 2 * errors[True]

def test_tracker_without_copy_requires_compensate_false():
    with pytest.raises(ValueError):
        run_async(source(3), SlowDetector(0.01), TrackerWithoutCopy())
    recs = run_async(source(5), SlowDetector(0.01), TrackerWithoutCopy(), compensate=False)
    assert len(recs) == 5

def test_worker_thread_stops_after_run():
    run_async(source(10), SlowDetector(0.02), CppTracker())
    assert not worker_alive()

def test_worker_thread_stops_when_generator_closed_early():
    gen = iter_async(source(50), SlowDetector(0.02), CppTracker())
    for _ in range(3):
        next(gen)
    gen.close()
    assert not worker_alive()

def test_detector_error_is_raised_in_main_thread():
    with pytest.raises(ValueError):
        run_async(source(30, dt=0.01), BrokenDetector(), CppTracker())
    assert not worker_alive()