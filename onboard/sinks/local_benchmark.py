"""
Приймачі для збереження результатів обробки: запис метрик у CSV,
створення відео з накладеними рамками та формування підсумку запуску.

Усі класи мають спільний інтерфейс із методами write(frame, record) і close()
та підтримують контекстний менеджер with. Завдяки цьому їх можна підключати
безпосередньо до циклу обробки разом із iter_sync або iter_async:

    with CsvSink("out.csv") as csv_sink:
        for frame, record in iter_sync(frames, detector, tracker):
            csv_sink.write(frame, record)
"""

import csv
import cv2
import numpy as np

CSV_COLUMNS = ["frame", "detected", "det_frame", "preprocess", "inference", "postprocess",
               "track", "total", "lag", "age_ms", "n_tracks"]
# кольори рамок (BGR), вибираються за номером треку
COLORS = [(0, 200, 0), (0, 160, 255), (255, 120, 0), (200, 0, 200),
          (0, 220, 220), (60, 60, 255), (255, 200, 0), (150, 255, 100)]

def draw_tracks(frame, tracks, names=None, fresh=True):
    """
    Повертає копію кадру з рамками треків.

        fresh=True  - кадр, на якому застосовано нову детекцію (товста рамка);
        fresh=False - положення лише передбачене трекером (тонка рамка).
    """
    out = frame.copy()
    thickness = 2 if fresh else 1
    for track_id, x1, y1, x2, y2, score, cls in tracks:
        track_id, cls = int(track_id), int(cls)
        color = COLORS[track_id % len(COLORS)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        name = names[cls] if names and 0 <= cls < len(names) else str(cls)
        label = f"#{track_id} {name} {score:.2f}"
        cv2.putText(out, label, (p1[0], max(12, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out

class CsvSink:
    """Записує по одному рядку на кадр: час етапів, запізнення, кількість треків."""

    def __init__(self, path):
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_COLUMNS)

    def write(self, frame, record):
        row = [ ]
        for column in CSV_COLUMNS:
            value = record[column]
            if isinstance(value, float):
                value = round(value, 4)
            elif isinstance(value, (bool, np.bool_)):
                value = int(value)
            row.append(value)
        self._writer.writerow(row)

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

class VideoSink:
    """Записує відео, на якому намальовано рамки треків."""

    def __init__(self, path, fps, names = None):
        self.path = str(path)
        self.fps = fps
        self.names = names
        self._writer = None

    def write(self, frame, record):
        if self._writer is None:
            height, width = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
        image = draw_tracks(frame, record["tracks"], self.names, fresh=record["detected"])
        self._writer.write(image)

    def close(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

def summarize(records, wall_seconds=None):
    """Підсумок за записами: середній час і p95 по етапах, FPS, частота детекцій, треки.

    Час етапів детектора рахується лише по кадрах, де був результат детектора.
    wall_seconds - реальний час усього запуску; з ним FPS і частота детекцій точніші
    (для async час кадру в циклі не включає роботу детектора).
    """
    detected = [r for r in records if r["detected"]]
    summary = {"frames": len(records), "detections": len(detected)}

    def stats(name, rows, key):
        values = np.array([r[key] for r in rows], dtype=float) if rows else np.zeros(1)
        summary[name + "_mean"] = float(values.mean())
        summary[name + "_p95"] = float(np.percentile(values, 95))

    for stage in ("preprocess", "inference", "postprocess"):
        stats(stage + "_ms", detected, stage)
    for stage in ("track", "total"):
        stats(stage + "_ms", records, stage)
    stats("lag_frames", detected, "lag")
    stats("age_ms", detected, "age_ms")

    if wall_seconds:
        summary["fps"] = len(records) / wall_seconds
        summary["detections_per_second"] = len(detected) / wall_seconds
    else:
        mean_total = summary["total_ms_mean"]
        summary["fps"] = 1000.0 / mean_total if mean_total > 0 else 0.0
        summary["detections_per_second"] = None
    summary["tracks_mean"] = float(np.mean([r["n_tracks"] for r in records])) if records else 0.0
    summary["unique_ids"] = len({int(t[0]) for r in records for t in r["tracks"]})
    return summary