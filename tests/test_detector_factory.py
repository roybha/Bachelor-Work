"""
Тести вибору детектора за форматом моделі (onboard/detectors/factory.py).
ONNX- та NCNN-моделі в тестах однакові за змістом (tests/ncnn_tiny_model.py), тож результати мають збігатися.
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ncnn_tiny_model import NAMES, SIZE, write_tiny_ncnn
from onboard.detectors.factory import create_detector, detect_backend

def solid(bgr):
    frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    frame[:, :] = bgr
    return frame

def write_tiny_onnx(path):
    """Така сама мала мережа, як у ncnn_tiny_model.py, але у форматі ONNX."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    w = np.zeros((6, 3, 1, 1), dtype=np.float32)
    w[4, 0, 0, 0] = 0.9
    w[5, 2, 0, 0] = 0.9
    b = np.array([8, 8, 4, 4, 0, 0], dtype=np.float32)
    nodes = [
        helper.make_node("Conv", ["images", "w", "b"], ["c"]),
        helper.make_node("Reshape", ["c", "shape"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, SIZE * SIZE])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b"),
         numpy_helper.from_array(np.array([1, 6, SIZE * SIZE], dtype=np.int64), "shape")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    entry = model.metadata_props.add()
    entry.key, entry.value = "names", str({i: n for i, n in enumerate(NAMES)})
    onnx.save(model, str(path))
    return path

# detect_backend

def test_directory_means_ncnn(tmp_path):
    assert detect_backend(tmp_path) == "ncnn"

@pytest.mark.parametrize("name", ["m.onnx", "m_int8.onnx", "m.onnx.enc", "M.ONNX"])
def test_onnx_files_mean_onnx(name):
    assert detect_backend(name) == "onnx"

def test_unknown_format_is_rejected():
    with pytest.raises(ValueError, match="формат"):
        detect_backend("model.tflite")

def test_explicit_backend_must_match_path(tmp_path):
    assert detect_backend("m.onnx", "onnx") == "onnx"
    assert detect_backend(tmp_path, "ncnn") == "ncnn"
    with pytest.raises(ValueError, match="backend"):
        detect_backend("m.onnx", "ncnn")
    with pytest.raises(ValueError, match="backend"):
        detect_backend(tmp_path, "onnx")

def test_unknown_backend_name_is_rejected():
    with pytest.raises(ValueError, match="backend"):
        detect_backend("m.onnx", "tensorrt")

# create_detector

def test_creates_onnx_detector_and_reads_names(tmp_path):
    from onboard.detectors.onnx_service import OnnxDetector
    path = write_tiny_onnx(tmp_path / "tiny.onnx")
    det = create_detector(path, imgsz=SIZE)
    assert isinstance(det, OnnxDetector)
    assert det.names == NAMES
    dets, _ = det.detect(solid((0, 0, 255)))
    assert dets.shape == (1, 6) and int(dets[0, 5]) == 0

def test_creates_ncnn_detector(tmp_path):
    pytest.importorskip("ncnn")
    from onboard.detectors.ncnn_service import NcnnDetector
    det = create_detector(write_tiny_ncnn(tmp_path / "t_ncnn_model"), imgsz=SIZE)
    assert isinstance(det, NcnnDetector)
    assert det.names == NAMES

def test_onnx_and_ncnn_give_identical_detections(tmp_path):
    pytest.importorskip("ncnn")
    onnx_det = create_detector(write_tiny_onnx(tmp_path / "tiny.onnx"), imgsz=SIZE)
    ncnn_det = create_detector(write_tiny_ncnn(tmp_path / "t_ncnn_model"), imgsz=SIZE)
    for color in [(0, 0, 255), (255, 0, 0), (0, 0, 0)]:
        a, _ = onnx_det.detect(solid(color))
        b, _ = ncnn_det.detect(solid(color))
        assert a.shape == b.shape
        assert np.allclose(a, b, atol=1e-4)

def test_encrypted_onnx_is_loaded_with_key(tmp_path):
    from cryptography.fernet import Fernet
    from onboard.security.model_loader import encrypt_file
    key = tmp_path / "secret.key"
    key.write_bytes(Fernet.generate_key())
    enc = encrypt_file(write_tiny_onnx(tmp_path / "tiny.onnx"), key)
    dets, _ = create_detector(enc, key, imgsz=SIZE).detect(solid((0, 0, 255)))
    assert int(dets[0, 5]) == 0