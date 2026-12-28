"""Експорт .pt -> .onnx (потрібен ultralytics; запускати на ПК/Colab).

Приклад:
  python benchmarks/export_models.py weights/yolo11n_best.pt
  python benchmarks/export_models.py weights/yolo11n_best.pt --encrypt secret.key
"""
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.security.model_loader import encrypt_file

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--encrypt", metavar="KEY_FILE", help="додатково створити .onnx.enc")
    a = ap.parse_args()

    onnx_path = Path(YOLO(a.pt).export(format="onnx", imgsz=a.imgsz, opset=12,
                                       simplify=True, dynamic=False))

    print("ONNX: ", onnx_path)
    if a.encrypt:
        print("Зашифровано: ", encrypt_file(onnx_path, a.encrypt))

if __name__ == "__main__":
    main()