"""Тест інструмента вимірювання швидкості трекера (tools/bench_tracker_speed.py) на малому прикладі."""
import csv
import os
import sys
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from bench_tracker_speed import (COLUMNS, format_table, make_detections, run_benchmark,  # noqa: E402
                                 save_csv, time_tracker, trackers)
import mytracker  # noqa: E402

def test_detections_are_prepared_in_advance():
    detections = make_detections(4, 60, seed=1)
    assert len(detections) == 60 and all(d.shape[1] == 6 for d in detections)

def test_too_short_scene_is_rejected():
    with pytest.raises(ValueError, match="кадрів"):
        make_detections(3, 10)

def test_time_tracker_returns_times_and_ids():
    update_us, predict_us, ids = time_tracker(mytracker.Tracker, make_detections(3, 60), predict_calls=5)
    assert len(update_us) == 60 and len(predict_us) == 5 and len(ids) == 60
    assert all(t > 0 for t in update_us + predict_us)

def test_benchmark_rows_and_identical_ids():
    rows = run_benchmark(object_counts=(3, 6), n_frames=60, repeats=1, predict_calls=5,
                         include_scipy=False)
    assert [(r["objects"], r["tracker"]) for r in rows] == [(3, "C++"), (3, "Python"),
                                                             (6, "C++"), (6, "Python")]
    assert all(r["same_ids_as_cpp"] for r in rows)           # Python-версія видає ті самі ID
    cpp = rows[0]
    assert cpp["slowdown_update"] == 1.0 and cpp["slowdown_predict"] == 1.0
    assert rows[1]["slowdown_update"] > 1.0                  # Python повільніший за C++

def test_scipy_row_appears_only_when_requested():
    assert "Python+SciPy" not in trackers(include_scipy=False)
    pytest.importorskip("scipy")
    assert "Python+SciPy" in trackers(include_scipy=True)

def test_table_and_csv(tmp_path):
    rows = run_benchmark(object_counts=(3,), n_frames=60, repeats=1, predict_calls=3,
                         include_scipy=False)
    assert "C++" in format_table(rows) and "Python" in format_table(rows)
    out = tmp_path / "s.csv"
    save_csv(rows, out)
    with open(out, encoding="utf-8") as f:
        assert list(next(csv.DictReader(f)).keys()) == COLUMNS
