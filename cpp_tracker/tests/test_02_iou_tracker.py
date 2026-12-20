from helpers import  dets, run_all
import mytracker

def box_at(x, y=100, w=50, h=40, score=0.9):
    # Рамка з лівим верхнім кутом (x, y).
    return (x, y, x + w, y + h, score, 0)


def test_one_object_keeps_id():
    tracker = mytracker.Tracker()
    ids = []
    for frame in range(20):
        out = tracker.update(dets([box_at(100 + 3 * frame)]))  # їде вправо
        assert len(out) == 1
        ids.append(int(out[0][0]))
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"


def test_two_objects_get_different_ids():
    tracker = mytracker.Tracker()
    out = tracker.update(dets([box_at(100), box_at(400)]))
    assert len(out) == 2
    assert out[0][0] != out[1][0]


def test_new_object_gets_new_id():
    # Новий об'єкт з'являється на виході з другого кадру (див. етап 5)
    tracker = mytracker.Tracker()
    first = tracker.update(dets([box_at(100)]))
    tracker.update(dets([box_at(102), box_at(500)]))
    third = tracker.update(dets([box_at(104), box_at(502)]))
    assert len(third) == 2
    ids = sorted(int(r[0]) for r in third)
    assert ids[0] == int(first[0][0]), "старий об'єкт втратив ID"
    assert ids[1] != ids[0]


def test_object_returns_after_short_gap():
    tracker = mytracker.Tracker()
    first_id = int(tracker.update(dets([box_at(100)]))[0][0])
    for _ in range(3):  # 3 кадри детектор нічого не бачить
        assert len(tracker.update(dets([]))) == 0
    out = tracker.update(dets([box_at(101)]))  # той самий об'єкт на місці
    assert int(out[0][0]) == first_id


def test_track_is_removed_after_long_gap():
    tracker = mytracker.Tracker(buffer=5)
    first_id = int(tracker.update(dets([box_at(100)]))[0][0])
    for _ in range(10):
        tracker.update(dets([]))
    tracker.update(dets([box_at(100)]))  # новий трек з'являється на виході з 2-го кадру
    out = tracker.update(dets([box_at(101)]))
    assert int(out[0][0]) != first_id, "старий трек мав бути видалений"


if __name__ == "__main__":
    run_all(globals())