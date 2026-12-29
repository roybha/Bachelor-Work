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
import shutil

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

def encrypt_file(model_path, key_path, out_path=None) -> Path:
    """Шифрує файл ключем Fernet за замовчуванням результат зберігається поруч з додатковим суфіксом .enc:
    model.onnx перетворюється на model.onnx.enc. Інше місце можна вказати в out_path.
    Вихідний файл не змінюється і не видаляється, тому його потрібно прибрати з пристрою самостійно.
    Повертає шлях до зашифрованого файлу.
    """
    src = Path(model_path)
    dst = Path(out_path) if out_path else src.with_name(src.name + ".enc")
    key = Path(key_path).read_bytes().strip()
    dst.write_bytes(Fernet(key).encrypt(src.read_bytes()))
    return dst

def _read_ncnn_file(folder, name, key_path) -> bytes:
    """Читає файл моделі NCNN. Якщо звичайного файлу немає, шукає name.enc і розшифровує в пам'яті."""
    plain = folder / name
    if plain.is_file():
        return plain.read_bytes()
    enc = folder / (name + ".enc")
    if enc.is_file():
        if not key_path:
            raise ValueError(f"Модель зашифрована ({enc.name}), потрібен файл ключа")
        key = Path(key_path).read_bytes().strip()
        return Fernet(key).decrypt(enc.read_bytes())
    raise FileNotFoundError(f"У папці {folder} немає ні {name}, ні {name}.enc")

def load_ncnn_model(model_dir, key_path=None):
    """
    Читає модель NCNN з папки. Повертає (param: str, weights: bytes, meta: dict)
     Усе зберігається в оперативній пам'яті, на диск нічого не пишеться.
    meta береться з metadata.yaml (назви класів і розмір входу); якщо файлу немає, це порожній словник.
    """
    folder = Path(model_dir)
    param = _read_ncnn_file(folder, NCNN_PARAM, key_path).decode("utf-8")
    weights = _read_ncnn_file(folder, NCNN_BIN, key_path)
    meta_path = folder / NCNN_META
    meta = yaml.safe_load(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    return param, weights, meta or {}

def encrypt_ncnn_dir(model_dir, key_path, out_dir=None) -> Path:
    """Створює зашифровану копію папки моделі NCNN.

    Файли model.ncnn.param та model.ncnn.bin шифруються й отримують суфікс .enc,
    metadata.yaml (назви класів) копіюється без змін. За замовчуванням нова папка
    називається так само, як вихідна, з додаванням _enc. Вихідна папка не змінюється.
    Повертає шлях до нової папки.
    """
    src = Path(model_dir)
    dst = Path(out_dir) if out_dir else src.with_name(src.name + "_enc")
    dst.mkdir(parents=True, exist_ok=True)
    for name in (NCNN_PARAM, NCNN_BIN):
        encrypt_file(src / name, key_path, out_path=dst / (name + ".enc"))
    if (src / NCNN_META).is_file() and dst.resolve() != src.resolve():
        shutil.copyfile(src / NCNN_META, dst / NCNN_META)
    return dst