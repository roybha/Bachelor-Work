import copy
from helpers import dets, run_all
import mytracker

def box_at(x, y=100.0, score=0.9, w=50.0, h=40.0):
    return (x, y, x + w, y + h, score, 0)

def tracker_with_one_object(frames=5, speed=6):
    tracker = mytracker.Tracker()
    for frame in range(frames):
        tracker.update(dets([box_at(100 + speed * frame)]))
    return tracker

def test_copy_has_same_state():
    original = tracker_with_one_object()
    clone = original.copy()
    for _ in range(3):
        a, b = original.predict(), clone.predict()
        assert a.tolist() == b.tolist(), f"{a} != {b}"

def test_copy_is_independent():
    original = tracker_with_one_object()
    reference = tracker_with_one_object()
    clone = original.copy()
    for _ in range(10):
        clone.predict()
    clone.update(dets([box_at(400), box_at(900, y=500)]))
    assert original.predict().tolist() == reference.predict().tolist()

def test_copy_has_own_id_counter():
    original = tracker_with_one_object()
    clone = original.copy()
    out_clone = clone.update(dets([box_at(130), box_at(900, y=500)]))
    out_original = original.update(dets([box_at(130), box_at(600, y=300)]))
    assert sorted(out_clone[:, 0].tolist()) == sorted(out_original[:, 0].tolist())

def test_copy_of_empty_tracker():
    clone = mytracker.Tracker().copy()
    assert len(clone.update(dets([box_at(10)]))) == 1   # копія працює як звичайний трекер
    assert len(clone.predict()) == 1
    assert len(mytracker.Tracker().copy().predict()) == 0

def test_python_copy_module():
    original = tracker_with_one_object()
    for clone in (copy.copy(original), copy.deepcopy(original)):
        assert clone.predict().tolist() == original.copy().predict().tolist()

if __name__ == "__main__":
    run_all(globals())