"""
Синхронний пайплайн обробки кадрів: детектор запускається кожен N-й кадр,
на решті виконується tracker.predict(). Повертає таймінги (мс) і треки по кожному кадру.
"""

import time
import numpy as np

def run_sync(frames, detector, tracker, detect_every_n=1):
    """Повертає список записів по кадрах з таймінгами в мс"""
    records = [ ]
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        timings = {"preprocess":0.0, "inference":0.0, "postprocess":0.0 }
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
        records.append({
            "frame": i,
            "detected": detected,
            **timings,
            "track": (t2 - t1) * 1e3,
            "total": (t2 - t0) * 1e3,
            "n_tracks": len(tracks),
            "tracks": np.asarray(tracks)
        })
    return records
