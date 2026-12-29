"""
Завантаження моделі: звичайний .onnx або зашифрований .enc (Fernet).

Розшифрований вміст лишається ТІЛЬКИ в оперативній пам'яті (bytes),
на диск / microSD нічого не пишеться.

Шифрування файлу (encrypt_file) виконується один раз на ПК після експорту моделі.
Це ускладнює прямий доступ до ваг, але не є повноцінним захистом: ключ лежить на тому самому пристрої.
"""
from pathlib import Path
from cryptography.fernet import Fernet
import yaml

# імена файлів у папці моделі NCNN (так їх створює експорт ultralytics)
NCNN_PARAM = "model.ncnn.param"
NCNN_BIN = "model.ncnn.bin"
NCNN_META = "metadata.yaml"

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

def load_ncnn_model(model_dir, key_path=None):
    """
    Читає модель NCNN з папки. Повертає (param: str, weights: bytes, meta: dict)
     Усе зберігається в оперативній пам'яті, на диск нічого не пишеться.
    meta береться з metadata.yaml (назви класів і розмір входу); якщо файлу немає, це порожній словник.
    """
    folder = Path(model_dir)
    param = (folder / NCNN_PARAM).read_text(encoding='utf-8')
    weights = (folder / NCNN_BIN).read_bytes()
    meta_path = folder / NCNN_META
    meta = yaml.safe_load(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    return param, weights, meta or {}