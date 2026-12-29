"""Експорт .pt -> .onnx та .pt -> NCNN (потрібен ultralytics; запускати на ПК/Colab).

Приклад:
  python benchmarks/export_models.py weights/yolo11n_best.pt
  python benchmarks/export_models.py weights/yolo11n_best.pt --encrypt secret.key
  python benchmarks/export_models.py weights/yolo11n_best.pt --format onnx ncnn

Результат NCNN: папка weights/yolo11n_best_ncnn_model/ з файлами
  model.ncnn.param   опис архітектури мережі
  model.ncnn.bin     ваги
  metadata.yaml      назви класів і розмір входу
Для експорту в NCNN ultralytics сам встановить пакети ncnn і pnnx (потрібен інтернет).
"""
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.security.model_loader import encrypt_file

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--format", nargs="+", choices=["onnx", "ncnn"], default=["onnx"],
                    help="формати експорту (за замовчуванням лише onnx)")
    ap.add_argument("--encrypt", metavar="KEY_FILE", help="додатково створити .onnx.enc")
    a = ap.parse_args(argv)
    if a.encrypt and "ncnn" in a.format:
        ap.error("--encrypt поки що працює лише з форматом onnx")
    return a

def main(argv=None):
    a = parse_args(argv)
    if "onnx" in a.format:
        onnx_path = Path(YOLO(a.pt).export(format="onnx", imgsz=a.imgsz, opset=12,
                                           simplify=True, dynamic=False))
        print("ONNX: ", onnx_path)
        if a.encrypt:
            print("Зашифровано: ", encrypt_file(onnx_path, a.encrypt))

    if "ncnn" in a.format:
        # кожен експорт виконується на свіжій копії моделі, бо експорт змінює її (злиття шарів)
        ncnn_dir = Path(YOLO(a.pt).export(format="ncnn", imgsz=a.imgsz))
        print("NCNN: ", ncnn_dir)

if __name__ == "__main__":
    main()