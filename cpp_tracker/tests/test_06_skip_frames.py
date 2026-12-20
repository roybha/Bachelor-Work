from helpers import dets, run_all
import mytracker


def box_at(x, y=100.0, score=0.9, w=50.0, h=40.0):
    return (x, y, x + w, y + h, score, 0)

def run_with_stride(stride, speed, frames=40):
    """Один об'єкт їде зі швидкістю speed пікселів за кадр.
    Детектор запускається кожен stride-й кадр. Повертає (ids, помилки позиції)."""
    tracker = mytracker.Tracker()
    ids, errors = [], []
    for frame in range(frames):
        true_x = 100 + speed * frame
        if frame % stride == 0:
            out = tracker.update(dets([box_at(true_x)]))
        else:
            out = tracker.predict()
        assert len(out) == 1, f"кадр {frame}: очікували 1 трек, отримали {len(out)}"
        ids.append(int(out[0][0]))
        if frame >= 12:  # дамо фільтру час, щоб дізнатися швидкість
            errors.append(abs(out[0][1] - true_x))
    return ids, errors

def test_stride_2_keeps_id():
    ids, _ = run_with_stride(stride=2, speed=6)
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"

def test_stride_4_keeps_id():
    ids, _ = run_with_stride(stride=4, speed=6)
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"

def test_predicted_position_is_close_to_truth():
    _, errors = run_with_stride(stride=4, speed=6)
    assert max(errors) < 8, f"прогноз занадто неточний: {max(errors):.1f} px"

def test_predict_moves_the_box():
    tracker = mytracker.Tracker()
    for frame in range(15):
        tracker.update(dets([box_at(100 + 5 * frame)]))
    before = tracker.predict()[0][1]
    after = tracker.predict()[0][1]
    assert 3.5 < after - before < 6.5, f"рамка зсунулася на {after - before:.2f} px"

def test_predict_on_empty_tracker():
    tracker = mytracker.Tracker()
    assert len(tracker.predict()) == 0

def test_reset_restarts_ids():
    tracker = mytracker.Tracker()
    tracker.update(dets([box_at(100)]))
    tracker.update(dets([box_at(102)]))
    tracker.reset()
    out = tracker.update(dets([box_at(500)]))
    assert int(out[0][0]) == 1

if __name__ == "__main__":
    run_all(globals())
