"""
Тести PyTorchDetector (onboard/detectors/pytorch_service.py).

Справжня модель PyTorch у тестах не потрібна: бібліотеки ultralytics і torch
підміняються простими заглушками. Перевіряється саме обгортка: перетворення результату
ultralytics на масив (N, 6), порожній результат, назви класів і вибір детектора за розширенням .pt.
"""
import sys
import types
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.detectors.factory import create_detector, detect_backend

class FakeTensor:
    """Імітує torch.Tensor настільки, щоб працював виклик .cpu().numpy()."""
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)
    def cpu(self):
        return self
    def numpy(self):
        return self.array
    def __len__(self):
        return len(self.array)

class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = FakeTensor(xyxy), FakeTensor(conf), FakeTensor(cls)
    def __len__(self):
        return len(self.xyxy)

class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes
        self.speed = {"preprocess": 1.5, "inference": 20.0, "postprocess": 2.5}

class FakeYOLO:
    """Заглушка ultralytics.YOLO. Запам'ятовує параметри виклику predict."""
    calls = []
    boxes = None

    def __init__(self, path):
        self.path = path
        self.names = {1: "Helicopter", 0: "Artillery"}      # порядок ключів навмисно змішано

    def predict(self, frame, **kwargs):
        FakeYOLO.calls.append(kwargs)
        return [FakeResult(FakeYOLO.boxes)]

@pytest.fixture
def fake_libs(monkeypatch):
    FakeYOLO.calls = []
    FakeYOLO.boxes = None
    threads = []
    ultralytics = types.ModuleType("ultralytics")
    ultralytics.YOLO = FakeYOLO
    torch = types.ModuleType("torch")
    torch.set_num_threads = threads.append
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return threads

def frame():
    return np.zeros((48, 64, 3), dtype=np.uint8)

def test_detections_are_converted_to_n_by_6(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    FakeYOLO.boxes = FakeBoxes([[1, 2, 30, 40], [5, 6, 20, 25]], [0.9, 0.4], [1, 0])
    dets, _ = PyTorchDetector("m.pt").detect(frame())
    assert dets.shape == (2, 6) and dets.dtype == np.float32
    assert np.allclose(dets[0], [1, 2, 30, 40, 0.9, 1])
    assert np.allclose(dets[1], [5, 6, 20, 25, 0.4, 0])

def test_no_detections_give_empty_array(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    FakeYOLO.boxes = FakeBoxes(np.zeros((0, 4)), [], [])
    dets, _ = PyTorchDetector("m.pt").detect(frame())
    assert dets.shape == (0, 6)
    FakeYOLO.boxes = None                       # ultralytics іноді не повертає boxes взагалі
    assert PyTorchDetector("m.pt").detect(frame())[0].shape == (0, 6)

def test_timings_come_from_ultralytics(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    FakeYOLO.boxes = FakeBoxes(np.zeros((0, 4)), [], [])
    _, timings = PyTorchDetector("m.pt").detect(frame())
    assert timings == {"preprocess": 1.5, "inference": 20.0, "postprocess": 2.5}

def test_names_are_sorted_by_class_index(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    assert PyTorchDetector("m.pt").names == ["Artillery", "Helicopter"]

def test_parameters_are_passed_to_ultralytics(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    FakeYOLO.boxes = FakeBoxes(np.zeros((0, 4)), [], [])
    PyTorchDetector("m.pt", imgsz=320, conf=0.01, iou=0.7, threads=2).detect(frame())
    call = FakeYOLO.calls[0]
    assert (call["imgsz"], call["conf"], call["iou"]) == (320, 0.01, 0.7)
    assert call["verbose"] is False and call["device"] == "cpu"
    assert fake_libs == [2]

def test_missing_ultralytics_gives_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)      # імпорт піднімає ImportError
    from onboard.detectors.pytorch_service import PyTorchDetector
    with pytest.raises(ImportError, match="ultralytics"):
        PyTorchDetector("m.pt")

def test_factory_picks_pytorch_for_pt_files(fake_libs):
    from onboard.detectors.pytorch_service import PyTorchDetector
    assert detect_backend("weights/m.pt") == "pytorch"
    assert detect_backend("weights/m.pt", "pytorch") == "pytorch"
    det = create_detector("weights/m.pt", conf=0.001, iou=0.7)
    assert isinstance(det, PyTorchDetector) and det.conf == 0.001

def test_pt_file_does_not_match_other_backend():
    with pytest.raises(ValueError, match="backend"):
        detect_backend("m.pt", "onnx")
