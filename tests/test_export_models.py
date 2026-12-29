"""
Тести розбору параметрів скрипта експорту (benchmarks/export_models.py).
Сам експорт потребує ultralytics і не перевіряється тут: його перевіряють командою з README етапу.
"""

import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.export_models import parse_args

def test_defaults_export_only_onnx():
    a = parse_args(["model.pt"])
    assert a.format == ["onnx"]
    assert a.imgsz == 640
    assert a.encrypt is None

def test_several_formats():
    a = parse_args(["model.pt", "--format", "onnx", "ncnn"])
    assert a.format == ["onnx", "ncnn"]

def test_unknown_format_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["model.pt", "--format", "tflite"])

def test_encrypt_with_onnx_is_allowed():
    a = parse_args(["model.pt", "--encrypt", "secret.key"])
    assert a.encrypt == "secret.key"

def test_encrypt_with_ncnn_is_allowed():
    a = parse_args(["model.pt", "--format", "onnx", "ncnn", "--encrypt", "secret.key"])
    assert a.format == ["onnx", "ncnn"] and a.encrypt == "secret.key"
