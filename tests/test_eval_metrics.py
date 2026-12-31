"""
Тести метрик точності (benchmarks/eval_metrics.py).

Прості випадки перевіряються з відомою відповіддю. Додатково результат порівнюється
з функціями бібліотеки ultralytics на випадкових даних (якщо вона встановлена).
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.eval_metrics import (Accumulator, IOU_THRESHOLDS, ap_per_class, box_iou,
                                     compute_ap, match_predictions, recommend_threshold,
                                     threshold_sweep)
# box_iou
def test_iou_of_identical_disjoint_and_half_overlapping_boxes():
    iou = box_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]])
    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == 0.0
    assert iou[0, 2] == pytest.approx(50 / 150)

def test_iou_with_empty_inputs_has_right_shape():
    assert box_iou(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)
    assert box_iou([[0, 0, 1, 1]], np.zeros((0, 4))).shape == (1, 0)

# match_predictions
def test_perfect_match_is_true_for_all_thresholds():
    tp = match_predictions(np.array([2]), np.array([2]), np.array([[1.0]]))
    assert tp.shape == (1, 10) and tp.all()

def test_match_depends_on_iou_threshold():
    # IoU 0.72 проходить пороги 0.50 ... 0.70 (п'ять перших), але не 0.75 і вище
    tp = match_predictions(np.array([0]), np.array([0]), np.array([[0.72]]))
    assert tp[0].tolist() == [True] * 5 + [False] * 5

def test_wrong_class_never_matches():
    tp = match_predictions(np.array([1]), np.array([0]), np.array([[0.99]]))
    assert not tp.any()

def test_one_object_is_matched_only_once():
    # дві детекції накривають один об'єкт: правильною вважається та, що перекривається більше
    tp = match_predictions(np.array([0, 0]), np.array([0]), np.array([[0.6, 0.9]]))
    assert tp[:, 0].tolist() == [False, True]

def test_no_predictions_or_no_objects():
    assert match_predictions(np.array([]), np.array([0]), np.zeros((1, 0))).shape == (0, 10)
    assert not match_predictions(np.array([0]), np.array([]), np.zeros((0, 1))).any()

# compute_ap і Accumulator
def test_ap_is_one_for_perfect_curve_and_zero_without_detections():
    # через граничну точку (1.0, 0.0) в ultralytics правило трапецій дає 0.995 замість 1.0
    assert compute_ap(np.array([0.5, 1.0]), np.array([1.0, 1.0])) == pytest.approx(0.995)
    assert compute_ap(np.array([]), np.array([])) == 0.0

def test_ap_example_with_one_false_positive():
    # прямокутник [0; 0.5] (0.50) + трикутник лінійної інтерполяції до (1.0, 0.0) (0.25)
    assert compute_ap(np.array([0.5]), np.array([1.0])) == pytest.approx(0.75)

def det(x1, y1, x2, y2, score, cls):
    return [x1, y1, x2, y2, score, cls]

def gt(cls, x1, y1, x2, y2):
    return [cls, x1, y1, x2, y2]

def test_perfect_detector_gets_map_one():
    acc = Accumulator()
    acc.add([det(0, 0, 10, 10, 0.9, 0), det(20, 20, 40, 40, 0.8, 1)],
            [gt(0, 0, 0, 10, 10), gt(1, 20, 20, 40, 40)])
    m = acc.compute()
    assert m["map50"] == pytest.approx(0.995) and m["map"] == pytest.approx(0.995)
    assert m["precision"] == pytest.approx(1.0) and m["recall"] == pytest.approx(1.0)
    assert m["images"] == 1 and m["objects"] == 2

def test_missing_everything_gives_zero():
    acc = Accumulator()
    acc.add(np.zeros((0, 6)), [gt(0, 0, 0, 10, 10)])
    m = acc.compute()
    assert m["map50"] == 0.0 and m["recall"] == 0.0

def test_only_false_positives_give_zero_ap():
    acc = Accumulator()
    acc.add([det(50, 50, 60, 60, 0.9, 0)], [gt(0, 0, 0, 10, 10)])
    assert acc.compute()["map50"] == 0.0

def test_map_averages_over_classes_present_in_labels():
    acc = Accumulator()
    # клас 0 знайдено, клас 1 пропущено; клас 2 у розмітці немає, хибна детекція його не враховується
    acc.add([det(0, 0, 10, 10, 0.9, 0), det(70, 70, 80, 80, 0.7, 2)],
            [gt(0, 0, 0, 10, 10), gt(1, 20, 20, 40, 40)])
    m = acc.compute()
    assert set(m["per_class"]) == {0, 1}
    assert m["per_class"][0]["ap50"] == pytest.approx(0.995)
    assert m["per_class"][1]["ap50"] == 0.0
    assert m["map50"] == pytest.approx(0.4975)

def test_stricter_iou_lowers_map():
    acc = Accumulator()
    acc.add([det(0, 0, 10, 10, 0.9, 0)], [gt(0, 1, 1, 11, 11)])   # IoU = 81/119 = 0.68
    m = acc.compute()
    assert m["map50"] == pytest.approx(0.995)
    assert 0 < m["map"] < m["map50"]

def test_no_labels_at_all_is_an_error():
    acc = Accumulator()
    acc.add([det(0, 0, 10, 10, 0.9, 0)], np.zeros((0, 5)))
    with pytest.raises(ValueError, match="розмітці"):
        acc.compute()

def test_images_without_objects_still_count_false_positives():
    acc = Accumulator()
    acc.add([det(0, 0, 10, 10, 0.9, 0)], [gt(0, 0, 0, 10, 10)])
    acc.add([det(0, 0, 10, 10, 0.95, 0)], np.zeros((0, 5)))        # хибна детекція на порожньому кадрі
    m = acc.compute()
    assert m["map50"] < 1.0 and m["images"] == 2

# threshold_sweep і recommend_threshold
def sweep_problem():
    # п'ять детекцій одного класу: впевненість від 0.9 до 0.1, правильні лише перші дві; в розмітці 4 об'єкти
    tp = np.zeros((5, 10), dtype=bool)
    tp[:2] = True
    return tp, np.array([0.9, 0.8, 0.7, 0.6, 0.1]), np.zeros(5), np.zeros(4)

def test_sweep_counts_at_each_threshold():
    rows = threshold_sweep(*sweep_problem(), [0.05, 0.65, 0.95])
    assert (rows[0]["tp"], rows[0]["fp"], rows[0]["fn"]) == (2, 3, 2)
    assert (rows[1]["tp"], rows[1]["fp"], rows[1]["fn"]) == (2, 1, 2)
    assert rows[1]["precision"] == pytest.approx(2 / 3)
    assert rows[1]["recall"] == pytest.approx(0.5)
    assert rows[2]["tp"] == 0 and rows[2]["precision"] == 1.0 and rows[2]["f1"] == 0.0

def test_recommend_best_f1_and_min_precision():
    rows = threshold_sweep(*sweep_problem(), [0.05, 0.65, 0.85])
    assert recommend_threshold(rows)["conf"] == 0.65          # F1: 0.44, 0.57 і 0.40
    assert recommend_threshold(rows, 0.99)["conf"] == 0.85    # лише з однією детекцією precision = 1
    assert recommend_threshold(rows, 1.5) is None
    assert recommend_threshold([]) is None

# звірка з ultralytics
def random_problem(seed):
    rng = np.random.default_rng(seed)
    n = 400
    tp = rng.random((n, 10)) < np.linspace(0.8, 0.1, 10)
    tp = np.sort(tp, axis=1)[:, ::-1].copy()                      # правильна для вищого порога означає правильна й для нижчих
    return tp, rng.random(n), rng.integers(0, 4, n).astype(float), rng.integers(0, 4, 300).astype(float)

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ap_per_class_agrees_with_ultralytics(seed):
    metrics = pytest.importorskip("ultralytics.utils.metrics")
    tp, conf, pred_cls, target_cls = random_problem(seed)
    ref = metrics.ap_per_class(tp, conf, pred_cls, target_cls)
    ours = ap_per_class(tp, conf, pred_cls, target_cls)
    assert np.array_equal(ref[6], ours["classes"])
    assert np.allclose(ref[5], ours["ap"], atol=1e-6)             # AP по класах і порогах
    assert np.allclose(ref[2], ours["p"], atol=1e-6)
    assert np.allclose(ref[3], ours["r"], atol=1e-6)
