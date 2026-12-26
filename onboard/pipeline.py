"""
Цикл обробки відео: детектор + трекер.

Синхронний режим: детектор викликається на кожному N-му кадрі,
на решті кадрів працює tracker.predict().

iter_sync віддає пару (кадр, запис) по одному кадру, тому результат можна
записувати у файл під час обробки. run_sync просто збирає всі записи в список.

Детектор і трекер передаються ззовні, тому цикл легко тестувати
з "фальшивим" детектором (див. tests/test_pipeline.py).
"""

import time
import numpy as np

def iter_sync(frames, detector, tracker, detect_every_n=1):
    """Генератор: для кожного кадру віддає (frame, record)."""
    if detect_every_n < 1:
        raise ValueError("detect_every_n має бути не меншим за 1")
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        timings = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
        if i % detect_every_n == 0:
            dets, timings = detector.detect(frame)
            t1 = time.perf_counter()
            tracks = tracker.update(dets)
            detected = True
        else:
            t1 = time.perf_counter()
            tracks = tracker.predict()
            detected = False
        t2 = time.perf_counter()
        record = {
            "frame": i,
            "detected": detected,
            "det_frame": i if detected else -1,
            **timings,
            "track": (t2 - t1) * 1e3,
            "total": (t2 - t0) * 1e3,
            "lag": 0,
            "age_ms": 0.0,
            "n_tracks": len(tracks),
            "tracks": np.asarray(tracks),
        }
        yield frame, record

def run_sync(frames, detector, tracker, detect_every_n=1):
     """Повертає список записів по кадрах з таймінгами в мс"""
     return [record for _, record in iter_sync(frames, detector, tracker, detect_every_n)]