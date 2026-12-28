"""
Завантаження моделі: звичайний .onnx або зашифрований .enc (Fernet).

Розшифрований вміст лишається ТІЛЬКИ в оперативній пам'яті (bytes),
на диск / microSD нічого не пишеться.

Шифрування файлу (encrypt_file) виконується один раз на ПК після експорту моделі.
Це ускладнює прямий доступ до ваг, але не є повноцінним захистом: ключ лежить на тому самому пристрої.
"""
from pathlib import Path
from cryptography.fernet import Fernet

def load_model_bytes(model_path, key_path=None) -> bytes:
    data = Path(model_path).read_bytes()
    if str(model_path).endswith('.enc'):
        key = Path(key_path).read_bytes().strip()
        data = Fernet(key).decrypt(data)
    return data

def encrypt_file(model_path, key_path) -> Path:
    """Шифрує файл ключем Fernet і зберігає результат поруч з додатковим суфіксом .enc.

    Наприклад, model.onnx перетворюється на model.onnx.enc. Вихідний файл не змінюється
    і не видаляється, тому його потрібно прибрати самостійно.
    Повертає шлях до зашифрованого файлу.
    """
    src = Path(model_path)
    dst = src.with_name(src.name + ".enc")
    key = Path(key_path).read_bytes().strip()
    dst.write_bytes(Fernet(key).encrypt(src.read_bytes()))
    return dst