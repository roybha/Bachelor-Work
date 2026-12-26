"""Тести запису CSV, відео та підсумку."""

import csv
import sys
import cv2
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.sinks.local_benchmark import CSV_COLUMNS, CsvSink, VideoSink, draw_tracks, summarize

TRACK = np.array([[7, 10, 10, 50, 40, 0.9, 2]], dtype=np.float32)

def make_record(i, detected=True, tracks=TRACK, lag=2):
    return {"frame": i, "detected": detected, "det_frame": i - lag if detected else -1,
            "preprocess": 5.0 if detected else 0.0,
            "inference": 50.0 if detected else 0.0, "postprocess": 1.0 if detected else 0.0,
            "track": 0.02, "total": 60.0 if detected else 0.03,
            "lag": lag if detected else 0, "age_ms": 80.0 if detected else 0.0,
            "n_tracks": len(tracks), "tracks": tracks}

def test_csv_has_header_and_one_row_per_frame(tmp_path):
    path = tmp_path / "out.csv"
    with CsvSink(path) as sink:
        for i in range(5):
            sink.write(None, make_record(i + 2, detected=(i % 2 == 0)))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 5
    assert [r["frame"] for r in rows] == ["2", "3", "4", "5", "6"]
    assert rows[0]["detected"] == "1" and rows[1]["detected"] == "0"
    assert rows[0]["det_frame"] == "0" and rows[1]["det_frame"] == "-1"

def test_draw_tracks_draws_box_and_keeps_original():
    frame = np.zeros((60, 80, 3), np.uint8)
    out = draw_tracks(frame, TRACK, names=["a", "b", "c", "d"])
    assert frame.sum() == 0                      # вхідний кадр не змінено
    assert out[10, 30].any()                     # на верхній межі рамки є колір
    assert not out[25, 30].any()                 # всередині рамки порожньо

def test_prediction_box_is_thinner_than_fresh_box():
    frame = np.zeros((60, 80, 3), np.uint8)
    fresh = draw_tracks(frame, TRACK, fresh=True)
    pred = draw_tracks(frame, TRACK, fresh=False)
    assert (fresh > 0).sum() > (pred > 0).sum()

def test_video_sink_writes_all_frames(tmp_path):
    path = tmp_path / "out.mp4"
    with VideoSink(path, fps=10) as sink:
        for i in range(10):
            sink.write(np.zeros((48, 64, 3), np.uint8), make_record(i))
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 10

def test_summarize_counts_only_result_frames_for_detector_stages():
    records = [make_record(2), make_record(3, detected=False),
               make_record(4), make_record(5, detected=False)]
    s = summarize(records)
    assert s["frames"] == 4 and s["detections"] == 2
    assert abs(s["inference_ms_mean"] - 50.0) < 1e-9
    assert abs(s["total_ms_mean"] - (60 + 0.03) / 2) < 1e-9
    assert s["unique_ids"] == 1
    assert s["lag_frames_mean"] == 2.0 and abs(s["age_ms_mean"] - 80.0) < 1e-9
    assert s["detections_per_second"] is None

def test_summarize_with_wall_time_gives_fps_and_detection_rate():
    records = [make_record(2), make_record(3, detected=False),
               make_record(4), make_record(5, detected=False)]
    s = summarize(records, wall_seconds=2.0)
    assert abs(s["fps"] - 2.0) < 1e-9
    assert abs(s["detections_per_second"] - 1.0) < 1e-9

def test_summarize_empty_run():
    s = summarize([])
    assert s["frames"] == 0 and s["unique_ids"] == 0
