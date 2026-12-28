"""
Тести спільної підготовки кадру і розбору виходу YOLO (onboard/detectors/yolo_common.py).
Модель не потрібна: вихід мережі будується вручну.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.detectors.yolo_common import decode, preprocess

NC = 4          # кількість класів
N = 20          # кількість кандидатів у синтетичному виході


def make_pred(objects):
    """Будує вихід моделі (4 + NC, N) з кількох об'єктів (cx, cy, w, h, клас, score)."""
    pred = np.zeros((4 + NC, N), dtype=np.float32)
    for i, (cx, cy, w, h, cls, score) in enumerate(objects):
        pred[0:4, i] = (cx, cy, w, h)
        pred[4 + cls, i] = score
    return pred


# ---------- preprocess ----------

def test_preprocess_shape_dtype_range():
    frame = np.random.randint(0, 256, (100, 200, 3), dtype=np.uint8)
    blob, scale, pad_x, pad_y = preprocess(frame, 64)
    assert blob.shape == (1, 3, 64, 64)
    assert blob.dtype == np.float32
    assert blob.min() >= 0.0 and blob.max() <= 1.0
    assert blob.flags["C_CONTIGUOUS"]


def test_preprocess_letterbox_geometry():
    # кадр 200x100 (ширина x висота) у квадраті 64: масштаб 0.32, зображення 64x32,
    # поля зверху й знизу по 16
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    _, scale, pad_x, pad_y = preprocess(frame, 64)
    assert abs(scale - 0.32) < 1e-9
    assert (pad_x, pad_y) == (0, 16)


def test_preprocess_padding_is_gray():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    blob, _, _, pad_y = preprocess(frame, 64)
    assert np.allclose(blob[0, :, :pad_y, :], 114 / 255.0)       # верхнє поле
    assert np.allclose(blob[0, :, 64 - pad_y:, :], 114 / 255.0)  # нижнє поле
    assert np.allclose(blob[0, :, pad_y:64 - pad_y, :], 0.0)     # саме зображення


def test_preprocess_converts_bgr_to_rgb():
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :, 0] = 255                                  # у BGR це синій канал
    blob, _, _, _ = preprocess(frame, 64)
    assert np.allclose(blob[0, 2], 1.0)                   # у RGB синій канал третій
    assert np.allclose(blob[0, 0], 0.0) and np.allclose(blob[0, 1], 0.0)


# ---------- decode ----------

def test_decode_empty_when_below_threshold():
    pred = make_pred([(32, 32, 10, 10, 1, 0.10)])         # оцінка нижча за поріг 0.25
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    assert dets.shape == (0, 6)
    assert dets.dtype == np.float32


def test_decode_maps_box_back_to_frame_coordinates():
    # кадр 200x100, imgsz 64: scale 0.32, pad (0, 16)
    # рамка в квадраті: центр (32, 32), розмір 16x8; у кадрі: центр (100, 50), розмір 50x25
    pred = make_pred([(32, 32, 16, 8, 2, 0.9)])
    dets = decode(pred, 0.32, 0, 16, 200, 100, conf=0.25, iou=0.45)
    assert dets.shape == (1, 6)
    x1, y1, x2, y2, score, cls = dets[0]
    assert np.allclose([x1, y1, x2, y2], [75, 37.5, 125, 62.5], atol=1e-3)
    assert abs(score - 0.9) < 1e-6
    assert int(cls) == 2


def test_decode_clips_box_to_frame():
    pred = make_pred([(2, 2, 40, 40, 0, 0.8)])           # виходить за межі кадру вліво і вгору
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    x1, y1, x2, y2 = dets[0, :4]
    assert x1 == 0 and y1 == 0
    assert 0 < x2 <= 64 and 0 < y2 <= 64


def test_decode_nms_removes_duplicate_of_same_class():
    pred = make_pred([(30, 30, 20, 20, 1, 0.9),
                      (31, 31, 20, 20, 1, 0.6)])         # майже та сама рамка, нижча оцінка
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    assert len(dets) == 1
    assert abs(dets[0, 4] - 0.9) < 1e-6                  # лишається рамка з вищою оцінкою


def test_decode_nms_keeps_overlapping_boxes_of_different_classes():
    pred = make_pred([(30, 30, 20, 20, 0, 0.9),
                      (30, 30, 20, 20, 3, 0.8)])         # однакова рамка, але різні класи
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    assert len(dets) == 2
    assert sorted(dets[:, 5].astype(int).tolist()) == [0, 3]


def test_decode_keeps_distant_boxes_of_same_class():
    pred = make_pred([(10, 10, 8, 8, 2, 0.9),
                      (50, 50, 8, 8, 2, 0.7)])           # рамки не перекриваються
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    assert len(dets) == 2


def test_decode_picks_class_with_highest_score():
    pred = make_pred([(30, 30, 20, 20, 1, 0.5)])
    pred[4 + 3, 0] = 0.7                                  # інший клас має вищу оцінку
    dets = decode(pred, 1.0, 0, 0, 64, 64, conf=0.25, iou=0.45)
    assert int(dets[0, 5]) == 3
    assert abs(dets[0, 4] - 0.7) < 1e-6