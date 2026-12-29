"""
Тести NcnnDetector на малій моделі NCNN, створеній у тесті (tests/ncnn_tiny_model.py).
Потрібен пакет ncnn. Червоний кадр дає клас 0, синій клас 1, чорний нічого.
"""

import sys
import numpy as np
import pytest
from pathlib import Path
from cryptography.fernet import Fernet
pytest.importorskip("ncnn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncnn_tiny_model import NAMES, SIZE, write_tiny_ncnn
from onboard.security.model_loader import encrypt_ncnn_dir
from onboard.detectors.ncnn_service import NcnnDetector

@pytest.fixture()
def model_dir(tmp_path):
    return write_tiny_ncnn(tmp_path / "tiny_ncnn_model")

def solid(bgr, size=SIZE):
    frame = np.zeros((size, size, 3), dtype=np.uint8)
    frame[:, :] = bgr
    return frame

def test_red_frame_gives_class_0_with_expected_box(model_dir):
    det = NcnnDetector(model_dir, imgsz=SIZE)
    dets, _ = det.detect(solid((0, 0, 255)))            # BGR: червоний
    assert dets.shape == (1, 6) and dets.dtype == np.float32
    assert np.allclose(dets[0, :4], [6, 6, 10, 10], atol=1e-3)
    assert dets[0, 4] == pytest.approx(0.9, abs=1e-3)
    assert int(dets[0, 5]) == 0

def test_blue_frame_gives_class_1(model_dir):
    dets, _ = NcnnDetector(model_dir, imgsz=SIZE).detect(solid((255, 0, 0)))   # BGR: синій
    assert dets.shape == (1, 6)
    assert int(dets[0, 5]) == 1

def test_black_frame_gives_no_detections(model_dir):
    dets, _ = NcnnDetector(model_dir, imgsz=SIZE).detect(solid((0, 0, 0)))
    assert dets.shape == (0, 6)

def test_boxes_are_scaled_back_to_larger_frame(model_dir):
    # кадр 32x32 стискається вдвічі до 16x16, тому рамка (6,6,10,10) повертається як (12,12,20,20)
    dets, _ = NcnnDetector(model_dir, imgsz=SIZE).detect(solid((0, 0, 255), size=32))
    assert np.allclose(dets[0, :4], [12, 12, 20, 20], atol=1e-3)

def test_timings_have_all_stages(model_dir):
    _, t = NcnnDetector(model_dir, imgsz=SIZE).detect(solid((0, 0, 255)))
    assert set(t) == {"preprocess", "inference", "postprocess"}
    assert all(v >= 0 for v in t.values())

def test_class_names_come_from_metadata(model_dir):
    assert NcnnDetector(model_dir, imgsz=SIZE).names == NAMES

def test_names_are_none_without_metadata(model_dir):
    (model_dir / "metadata.yaml").unlink()
    assert NcnnDetector(model_dir, imgsz=SIZE).names is None

def test_wrong_imgsz_is_rejected(model_dir):
    with pytest.raises(ValueError, match="imgsz"):
        NcnnDetector(model_dir, imgsz=640)

def test_missing_model_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        NcnnDetector(tmp_path, imgsz=SIZE)

def test_conf_threshold_is_applied(model_dir):
    dets, _ = NcnnDetector(model_dir, imgsz=SIZE, conf=0.95).detect(solid((0, 0, 255)))
    assert len(dets) == 0                               # оцінка 0.9 нижча за поріг

def test_detection_writes_nothing_to_disk(model_dir):
    before = sorted(p.name for p in model_dir.iterdir())
    det = NcnnDetector(model_dir, imgsz=SIZE)
    det.detect(solid((0, 0, 255)))
    assert sorted(p.name for p in model_dir.iterdir()) == before

def test_many_calls_are_stable(model_dir):
    det = NcnnDetector(model_dir, imgsz=SIZE)
    first, _ = det.detect(solid((0, 0, 255)))
    for _ in range(20):
        again, _ = det.detect(solid((0, 0, 255)))
    assert np.array_equal(first, again)

def test_encrypted_model_gives_same_detections(model_dir, tmp_path):
    key = tmp_path / "secret.key"
    key.write_bytes(Fernet.generate_key())
    enc_dir = encrypt_ncnn_dir(model_dir, key)

    plain = NcnnDetector(model_dir, imgsz=SIZE).detect(solid((0, 0, 255)))[0]
    encrypted = NcnnDetector(enc_dir, key=key, imgsz=SIZE)
    assert np.array_equal(encrypted.detect(solid((0, 0, 255)))[0], plain)
    assert encrypted.names == NAMES

def test_loading_encrypted_model_writes_nothing_to_disk(model_dir, tmp_path):
    key = tmp_path / "secret.key"
    key.write_bytes(Fernet.generate_key())
    enc_dir = encrypt_ncnn_dir(model_dir, key)
    before = sorted(p.name for p in enc_dir.iterdir())
    NcnnDetector(enc_dir, key=key, imgsz=SIZE).detect(solid((0, 0, 255)))
    assert sorted(p.name for p in enc_dir.iterdir()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [model_dir.name, enc_dir.name, "secret.key"])
