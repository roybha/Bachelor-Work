"""Тести метрик стабільності треків (benchmarks/tracking_metrics.py)."""

import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.tracking_metrics import compare_with_reference, track_histories, track_stats

def row(track_id, x=0.0, cls=0):
    return [track_id, x, 0, x + 10, 10, 0.9, cls]

def record(*rows):
    return {"tracks": np.array(rows, dtype=np.float32).reshape(-1, 7)}

def test_histories_list_frames_of_each_id():
    records = [record(row(1), row(2)), record(row(1)), record()]
    assert track_histories(records) == {1: [0, 1], 2: [0]}

def test_stable_tracks_have_no_fragmentation():
    records = [record(row(1), row(2)) for _ in range(20)]
    s = track_stats(records)
    assert s["frames"] == 20 and s["unique_ids"] == 2
    assert s["tracks_per_frame"] == 2.0
    assert s["mean_track_length"] == 20 and s["median_track_length"] == 20
    assert s["fragmented_percent"] == 0.0 and s["short_percent"] == 0.0

def test_gap_in_frames_counts_as_fragmented():
    # ID 1 пропадає на двох кадрах і з'являється знову, ID 2 стабільний
    records = [record(row(1), row(2)), record(row(2)), record(row(2)), record(row(1), row(2))]
    s = track_stats(records)
    assert s["fragmented_percent"] == 50.0
    assert s["mean_track_length"] == pytest.approx(3.0)        # (2 + 4) / 2

def test_short_tracks_are_counted():
    records = [record(row(1), row(i + 10)) for i in range(20)]     # ID 1 живе 20 кадрів, решта по одному
    s = track_stats(records, short_frames=10)
    assert s["unique_ids"] == 21
    assert s["short_percent"] == pytest.approx(100 * 20 / 21)
    assert s["median_track_length"] == 1

def test_id_switch_increases_unique_ids():
    # той самий об'єкт на кадрах 0-4 має ID 1, а на 5-9 ID 2
    records = [record(row(1)) for _ in range(5)] + [record(row(2)) for _ in range(5)]
    s = track_stats(records)
    assert s["unique_ids"] == 2 and s["mean_track_length"] == 5
    assert s["fragmented_percent"] == 0.0                 # кожен ID сам по собі безперервний

def test_empty_input_and_empty_frames():
    assert track_stats([])["unique_ids"] == 0
    s = track_stats([record(), record()])
    assert s["unique_ids"] == 0 and s["tracks_per_frame"] == 0.0 and s["mean_track_length"] == 0.0
    assert s["fragmented_percent"] == 0.0

def test_records_with_plain_empty_lists_are_accepted():
    assert track_stats([{"tracks": []}, {"tracks": np.zeros((0, 7))}])["unique_ids"] == 0

# порівняння з еталоном
def test_identical_runs_match_perfectly():
    records = [record(row(1, x=10 * k), row(2, x=300)) for k in range(5)]
    c = compare_with_reference(records, records)
    assert c["frames"] == 5 and c["matched"] == 10
    assert c["mean_iou"] == pytest.approx(1.0)
    assert c["recall"] == 1.0 and c["precision"] == 1.0 and c["id_switches"] == 0

def test_shifted_boxes_lower_iou_but_still_match():
    ref = [record(row(1, x=0))]
    test = [record(row(1, x=2))]                          # рамки 10 px завширшки, зсув 2 px: IoU = 8/12
    c = compare_with_reference(ref, test)
    assert c["mean_iou"] == pytest.approx(8 / 12, abs=1e-3)
    assert c["recall"] == 1.0

def test_missing_and_extra_tracks_change_recall_and_precision():
    ref = [record(row(1, x=0), row(2, x=300))]
    test = [record(row(1, x=0), row(9, x=600))]           # об'єкт 2 пропущено, об'єкт 9 зайвий
    c = compare_with_reference(ref, test)
    assert c["matched"] == 1 and c["recall"] == 0.5 and c["precision"] == 0.5

def test_class_must_match():
    ref = [record(row(1, cls=0))]
    test = [record(row(1, cls=2))]
    assert compare_with_reference(ref, test)["matched"] == 0

def test_id_switch_is_counted_once_per_change():
    # той самий об'єкт еталона (ID 1): досліджуваний запуск спершу називає його 5, потім 6
    ref = [record(row(1)) for _ in range(6)]
    test = [record(row(5)) for _ in range(3)] + [record(row(6)) for _ in range(3)]
    assert compare_with_reference(ref, test)["id_switches"] == 1

def test_switch_is_counted_after_a_gap_too():
    ref = [record(row(1)) for _ in range(3)]
    test = [record(row(5)), record(), record(row(6))]
    assert compare_with_reference(ref, test)["id_switches"] == 1

def test_different_lengths_use_common_part():
    ref = [record(row(1)) for _ in range(5)]
    test = [record(row(1)) for _ in range(3)]
    assert compare_with_reference(ref, test)["frames"] == 3

def test_no_tracks_gives_nan_ratios():
    c = compare_with_reference([record()], [record()])
    assert np.isnan(c["recall"]) and np.isnan(c["mean_iou"]) and c["id_switches"] == 0
