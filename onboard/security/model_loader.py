"""
Завантаження моделі: звичайний .onnx або зашифрований .enc (Fernet).

Розшифрований вміст лишається ТІЛЬКИ в оперативній пам'яті (bytes),
на диск / microSD нічого не пишеться.
"""
from pathlib import Path
from cryptography.fernet import Fernet

def load_model_bytes(model_path, key_path=None) -> bytes:
    data = Path(model_path).read_bytes()
    if str(model_path).endswith('.enc'):
        key = Path(key_path).read_bytes().strip()
        data = Fernet(key).decrypt(data)
    return data