"""
Шифрує готову модель ключем Fernet (запускається на ПК).

Результат зберігається окремо від оригіналу:
  - для файлу .onnx поруч створюється .onnx.enc;
  - для папки NCNN створюється нова папка з суфіксом _enc, де файли
    model.ncnn.param і model.ncnn.bin зашифровані, а metadata.yaml скопійовано без змін.

Вихідні файли лишаються на місці — не переносьте їх на Raspberry Pi разом із зашифрованими.

Приклади:
  python benchmarks/encrypt_model.py weights/yolo11n_int8.onnx secret.key
  python benchmarks/encrypt_model.py weights/yolo11n_ncnn_model secret.key
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.security.model_loader import encrypt_file, encrypt_ncnn_dir

def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("model", help="шлях до файлу .onnx або папки з моделлю NCNN")
    ap.add_argument("key", help="шлях до файлу ключа Fernet (наприклад, secret.key)")
    a = ap.parse_args(argv)

    path = Path(a.model)
    if path.is_dir():
        result = encrypt_ncnn_dir(path, a.key)
    elif path.is_file():
        result = encrypt_file(path, a.key)
    else:
        sys.exit(f"Не знайдено: {path}")

    print("Зашифровано:", result)
    return result

if __name__ == "__main__":
    main()
