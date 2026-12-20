import numpy as np
from helpers import dets, run_all
import mytracker

def box_at(x, y=100.0, w=40.0, h=40.0, score=0.9):
    return (x, y, x + w, y + h, score, 0)

def test_fast_object_with_missing_detection():
    """Об'єкт рухається по 15 пікселів за кадр. Детектор пропускає один кадр.

    Без прогнозу руху рамка на кадрі після пропуску вже далеко від старої
    (IoU = 0.14 < 0.3), і трек губиться (новий ID).
    З фільтром Калмана прогноз "їде" разом з об'єктом, і ID зберігається.
    """
    tracker = mytracker.Tracker()
    ids = []
    for frame in range(16):
        if frame == 10:
            tracker.update(dets([]))  # детектор нічого не побачив
            continue
        out = tracker.update(dets([box_at(15.0 * frame)]))
        assert len(out) == 1, f"кадр {frame}: очікували 1 трек, отримали {len(out)}"
        ids.append(int(out[0][0]))
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"

def test_two_missing_frames_at_speed():
    """20 пікселів за кадр, ширина 40: між сусідніми кадрами IoU = 0.33 (ок).
    Детектор пропускає ДВА кадри підряд, об'єкт зміщується на 60 пікселів,
    тобто рамки вже зовсім не перетинаються. Прогноз руху це "бачить"."""
    tracker = mytracker.Tracker()
    ids = []
    for frame in range(20):
        if frame in (10, 11):
            tracker.update(dets([]))
            continue
        out = tracker.update(dets([box_at(20.0 * frame)]))
        assert len(out) == 1, f"кадр {frame}: очікували 1 трек, отримали {len(out)}"
        ids.append(int(out[0][0]))
    assert len(set(ids)) == 1, f"ID змінювався: {ids}"

def test_smoothing_reduces_noise():
    """Нерухомий об'єкт, детектор "тремтить" на +-3 пікселі.
    Вихід трекера має тремтіти менше, ніж вхід. (Параметри фільтра взято з
    ByteTrack: вони довіряють детектору, тому згладжування помірне.)"""
    rng = np.random.default_rng(1)
    tracker = mytracker.Tracker()
    raw, filtered = [], []
    for frame in range(60):
        x = 200 + rng.normal(0, 3)
        out = tracker.update(dets([box_at(x)]))
        if frame >= 10:  # дамо фільтру час на розгін
            raw.append(x)
            filtered.append(out[0][1])
    assert np.std(filtered) < 0.85 * np.std(raw), (np.std(filtered), np.std(raw))

def test_old_tests_still_work():
    """Простий випадок з попередніх етапів: один об'єкт, ID не змінюється."""
    tracker = mytracker.Tracker()
    ids = {int(tracker.update(dets([box_at(100 + 3 * f)]))[0][0]) for f in range(20)}
    assert len(ids) == 1

if __name__ == "__main__":
    run_all(globals())
