"""
Цикл обробки відео: детектор + трекер.

Синхронний режим: детектор викликається на кожному N-му кадрі,
на решті кадрів працює tracker.predict().

iter_sync віддає пару (кадр, запис) по одному кадру, тому результат можна
записувати у файл під час обробки. run_sync просто збирає всі записи в список.

Детектор і трекер передаються ззовні, тому цикл легко тестувати
з "фальшивим" детектором (див. tests/test_pipeline.py).
"""
import threading
import time
from time import perf_counter
from onboard.trackers.delay_compensator import DelayCompensator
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

class _DetectorWorker(threading.Thread):
    """Фоновий потік: бере найсвіжіший кадр, запускає детектор, зберігає результат."""

    def __init__(self, detector):
        super().__init__(name="detector-worker", daemon=True)
        self.detector = detector
        self.error = None
        self._cond = threading.Condition()
        self._pending = None
        self._result = None
        self._finish = False

    def submit(self, index, frame):
        with self._cond:
            self._pending = (index, frame, time.perf_counter())
            self._cond.notify()

    def take_result(self):
        """Забирає готовий результат (чи None) і очищає його."""
        with self._cond:
            result, self._result = self._result, None
            return result

    def stop(self):
        with self._cond:
            self._finish = True
            self._cond.notify()
        self.join()

    def run(self):
        while True:
            with self._cond:
                while self._pending is None and not self._finish:
                    self._cond.wait()
                if self._finish:
                    return
                index, frame, submitted = self._pending
                self._pending = None
            try:
                dets, timings = self.detector.detect(frame)
            except Exception as error:
                self.error = error
                return
            with self._cond:
                self._result = (index, dets, timings, submitted)

def iter_async(frames, detector, tracker, fps=None, compensate=True):
    """Генератор: для кожного кадру віддає (frame, record).

       fps:        частота джерела. Для відеофайлу між кадрами робляться паузи, щоб
                   імітувати камеру. Якщо fps не вказано, кадри йдуть без пауз.
       compensate: True - компенсувати запізнення детектора (потрібен tracker.copy());
                   False - передавати трекеру запізнілі рамки як свіжі (для порівняння).
       """
    if compensate and not hasattr(tracker, "copy"):
        raise ValueError("Для compensate=True трекер має підтримувати copy()")
    compensator = DelayCompensator(tracker) if compensate else None
    worker = _DetectorWorker(detector)
    worker.start()
    start = time.perf_counter()
    try:
        for i, frame in enumerate(frames):
            if i == 0:
                start = time.perf_counter()
            if fps:
                pause = start + i / fps - time.perf_counter()
                if pause > 0:
                    time.sleep(pause)
            if worker.error is not None:
                raise worker.error

            t0 = time.perf_counter()
            result = worker.take_result()
            worker.submit(i, frame)  # детектор одразу береться за новий кадр
            timings = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
            det_frame, lag, age_ms = -1, 0, 0.0
            if result is not None:
                det_frame, dets, timings, submitted = result
                lag = i - det_frame
                age_ms = (time.perf_counter() - submitted) * 1e3
            if compensate:
                if result is not None:
                    compensator.apply(det_frame, dets)
                tracks = compensator.tracks_at(i)
            elif result is not None:
                tracks = tracker.update(dets)
            else:
                tracks = tracker.predict()
            t1 = time.perf_counter()
            record = {
                "frame": i,
                "detected": result is not None,
                "det_frame": det_frame,
                **timings,
                "track": (t1 - t0) * 1e3,
                "total": (t1 - t0) * 1e3,
                "lag": lag,
                "age_ms": age_ms,
                "n_tracks": len(tracks),
                "tracks": np.asarray(tracks),
            }
            yield frame, record
        if worker.error is not None:
            raise worker.error
    finally:
        worker.stop()

def run_async(frames, detector, tracker, fps=None, compensate=True):
    """Повертає список записів по кадрах (dict)."""
    return [record for _, record in iter_async(frames, detector, tracker, fps, compensate)]
