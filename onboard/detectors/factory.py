"""
Вибір детектора за форматом моделі.

Модель задається шляхом:
  файл .onnx або .onnx.enc   ->  OnnxDetector (ONNX Runtime, FP32 або INT8)
  папка (model.ncnn.param та інші) ->  NcnnDetector (NCNN)
  файл .pt                         ->  PyTorchDetector (лише для ПК, еталон точності)
Формат визначається автоматично (backend="auto") або вказується явно.
"""
from pathlib import Path
BACKENDS = ("auto", "onnx", "ncnn", "pytorch")

def detect_backend(path, backend="auto"):
    """Повертає "onnx", "ncnn" або "pytorch". Для невідомого формату або невідповідності шляху викликає ValueError."""
    if backend not in BACKENDS:
        raise ValueError(f"model.backend має бути одним із {', '.join(BACKENDS)}, а не {backend!r}")
    p = Path(path)
    name = p.name.lower()
    if p.is_dir():
        found = "ncnn"
    elif name.endswith(".onnx") or name.endswith(".onnx.enc"):
        found = "onnx"
    elif name.endswith(".pt"):
        found = "pytorch"
    else:
        raise ValueError(f"Невідомий формат моделі: {path} "
                         f"(очікується файл .onnx, .onnx.enc, .pt або папка моделі NCNN)")
    if backend != "auto" and backend != found:
        what = "папка" if found == "ncnn" else "файл"
        raise ValueError(f"model.backend={backend}, але за шляхом {path} це {what} формату {found}")
    return found

def create_detector(path, key=None, backend="auto", imgsz=640, conf=0.25, iou=0.45, threads=4):
    """Створює детектор за шляхом до моделі. Усі детектори мають однаковий інтерфейс detect(frame)."""
    kind = detect_backend(path, backend)
    if kind == "pytorch":
        from onboard.detectors.pytorch_service import PyTorchDetector
        return PyTorchDetector(path, imgsz=imgsz, conf=conf, iou=iou, threads=threads)
    if kind == "ncnn":
        from onboard.detectors.ncnn_service import NcnnDetector
        return NcnnDetector(path, key=key, imgsz=imgsz, conf=conf, iou=iou, threads=threads)
    from onboard.detectors.onnx_service import OnnxDetector
    from onboard.security.model_loader import load_model_bytes
    # якщо модель зашифрована, вона розшифровується лише в оперативній пам'яті
    return OnnxDetector(load_model_bytes(path, key), imgsz=imgsz, conf=conf, iou=iou,
                        threads=threads)
