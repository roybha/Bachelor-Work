from helpers import dets, run_all
import mytracker

def box_at(x, y=100.0, score=0.9, w=50.0, h=40.0):
    return (x, y, x + w, y + h, score, 0)

def test_weak_detections_never_create_tracks():
    """Детекції зі score 0.3 можуть лише продовжувати треки, не створювати."""
    tracker = mytracker.Tracker()
    for frame in range(10):
        out = tracker.update(dets([box_at(100, score=0.3)]))
        assert len(out) == 0

def test_score_just_above_threshold_does_not_start_track():
    """Для створення треку потрібен score >= high_thresh + 0.1 = 0.6."""
    tracker = mytracker.Tracker()
    for frame in range(10):
        out = tracker.update(dets([box_at(100, score=0.55)]))
        assert len(out) == 0

def test_weak_detection_continues_existing_track():
    """Об'єкт частково прихований: на кількох кадрах score падає до 0.3.
    Трек має зберегти ID."""
    tracker = mytracker.Tracker()
    scores = [0.9] * 5 + [0.3] * 4 + [0.9] * 3
    ids = []
    for frame, score in enumerate(scores):
        out = tracker.update(dets([box_at(100 + 2 * frame, score=score)]))
        assert len(out) == 1, f"кадр {frame}: трек зник"
        ids.append(int(out[0][0]))
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"

def test_new_object_appears_from_second_frame():
    tracker = mytracker.Tracker()
    tracker.update(dets([box_at(100)]))
    out2 = tracker.update(dets([box_at(102), box_at(500)]))
    assert len(out2) == 1, "новий об'єкт не повинен з'явитися на першому ж кадрі"
    out3 = tracker.update(dets([box_at(104), box_at(502)]))
    assert len(out3) == 2

def test_one_frame_false_positive_is_not_shown():
    tracker = mytracker.Tracker()
    tracker.update(dets([box_at(100)]))
    out = tracker.update(dets([box_at(102), box_at(700, y=300)]))  # хибне спрацювання
    assert len(out) == 1
    out = tracker.update(dets([box_at(104)]))  # воно не повторилося
    assert len(out) == 1

def test_lost_track_recovers_with_same_id():
    tracker = mytracker.Tracker(buffer=30)
    first_id = int(tracker.update(dets([box_at(100)]))[0][0])
    for _ in range(10):
        tracker.update(dets([]))
    out = tracker.update(dets([box_at(100)]))
    assert len(out) == 1 and int(out[0][0]) == first_id

def test_lost_track_is_removed_after_buffer():
    tracker = mytracker.Tracker(buffer=5)
    first_id = int(tracker.update(dets([box_at(100)]))[0][0])
    for _ in range(10):
        tracker.update(dets([]))
    tracker.update(dets([box_at(100)]))
    out = tracker.update(dets([box_at(101)]))
    assert int(out[0][0]) != first_id

if __name__ == "__main__":
    run_all(globals())
