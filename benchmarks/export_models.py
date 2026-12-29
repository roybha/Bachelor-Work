"""
Експорт моделі YOLO з формату .pt у ONNX та/або NCNN.

Скрипт використовує ultralytics і розрахований на запуск на ПК або в Colab.

Приклади:
  python benchmarks/export_models.py weights/yolo11n_best.pt
  python benchmarks/export_models.py weights/yolo11n_best.pt --encrypt secret.key
  python benchmarks/export_models.py weights/yolo11n_best.pt --format onnx ncnn
  python benchmarks/export_models.py weights/yolo11n_best.pt --format ncnn --encrypt secret.key

Під час експорту в NCNN створюється папка <модель>_ncnn_model/ із файлами:
  model.ncnn.param  — опис архітектури мережі
  model.ncnn.bin    — ваги моделі
  metadata.yaml     — назви класів і розмір входу

З прапорцем --encrypt додатково створюються:
  - .onnx.enc поруч з .onnx (для формату onnx);
  - папка <модель>_ncnn_model_enc/ із зашифрованими model.ncnn.param.enc і
    model.ncnn.bin.enc та незміненим metadata.yaml (для формату ncnn).

Під час першого експорту в NCNN пакет ultralytics за потреби сам встановить
ncnn і pnnx (потрібен доступ до інтернету).
"""
import argparse
import sys
from pathlib import Path
from ultralytics import YOLO
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.security.model_loader import encrypt_file, encrypt_ncnn_dir

def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("pt", help="шлях до файлу ваг .pt")
    ap.add_argument("--imgsz", type=int, default=640, help="розмір вхідного зображення")
    ap.add_argument(
        "--format",
        nargs="+",
        choices=["onnx", "ncnn"],
        default=["onnx"],
        help="формати експорту (за замовчуванням лише onnx)",
    )
    ap.add_argument(
        "--encrypt",
        metavar="KEY_FILE",
        help="зашифрувати результат ключем Fernet (.onnx.enc та/або <модель>_ncnn_model_enc/)",
    )
    return ap.parse_args(argv)

def main(argv=None):
    a = parse_args(argv)

    if "onnx" in a.format:
        onnx_path = Path(
            YOLO(a.pt).export(
                format="onnx",
                imgsz=a.imgsz,
                opset=12,
                simplify=True,
                dynamic=False,
            )
        )
        print("ONNX:", onnx_path)
        if a.encrypt:
            print("Зашифровано:", encrypt_file(onnx_path, a.encrypt))

    if "ncnn" in a.format:
        # Кожен експорт запускається на свіжій копії моделі, бо export() змінює її (злиття шарів)
        ncnn_dir = Path(YOLO(a.pt).export(format="ncnn", imgsz=a.imgsz))
        print("NCNN:", ncnn_dir)
        if a.encrypt:
            print("Зашифровано:", encrypt_ncnn_dir(ncnn_dir, a.encrypt))

if __name__ == "__main__":
    main()