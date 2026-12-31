"""
Читання датасету з розміткою у форматі YOLO для оцінки точності.

Датасет описує файл data.yaml (такий самий, як під час навчання в ultralytics):

  path: .                  # корінь датасету (відносно папки з data.yaml)
  val: images/val          # папка із зображеннями, текстовий список шляхів або список папок
  names: {0: Artillery, 1: Helicopter, 2: Tank, 3: Truck}

Для кожного зображення розмітка лежить у файлі .txt з тим самим іменем у папці labels
(images/val/a.jpg -> labels/val/a.txt). Один рядок описує один об'єкт:
  клас  cx  cy  w  h        (координати від 0 до 1 відносно розмірів зображення)
Відсутній файл розмітки означає, що на зображенні немає жодного об'єкта.
Якщо в рядку більше п'яти чисел, це контур об'єкта (сегментація), тоді береться
найменша рамка навколо нього.

Розмітка повертається в пікселях: масив (n, 5) з рядками  cls, x1, y1, x2, y2.
Це зручно для порівняння з детекціями детекторів, які теж видають координати в пікселях.
"""

from pathlib import Path
import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def load_data_yaml(path):
    """Читає data.yaml. Повертає словник: root (корінь датасету), names (список назв класів), cfg (увесь файл)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл опису датасету не знайдено: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "names" not in cfg:
        raise ValueError(f"У {path} немає поля names (назви класів)")
    names = cfg["names"]
    if isinstance(names, dict):                       # {0: 'a', 1: 'b'} -> ['a', 'b']
        names = [names[k] for k in sorted(names)]
    root = (path.parent / cfg.get("path", ".")).resolve()
    return {"root": root, "names": list(names), "cfg": cfg}

def list_images(data, split):
    """Повертає відсортований список зображень вибраної частини датасету (split: train, val або test)."""
    entry = data["cfg"].get(split)
    if entry is None:
        raise ValueError(f"У data.yaml немає частини {split!r}")
    entries = entry if isinstance(entry, list) else [entry]
    images = []
    for item in entries:
        p = Path(item)
        p = p if p.is_absolute() else data["root"] / p
        if p.is_dir():
            images += [f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES]
        elif p.is_file() and p.suffix == ".txt":      # текстовий список шляхів, по одному в рядку
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                f = Path(line.replace("./", str(p.parent) + "/", 1) if line.startswith("./") else line)
                images.append(f if f.is_absolute() else data["root"] / f)
        else:
            raise FileNotFoundError(f"Шлях з data.yaml не знайдено: {p}")
    if not images:
        raise ValueError(f"У частині {split!r} немає зображень")
    return sorted(images)

def label_path(image):
    """Шлях до файлу розмітки: остання папка images замінюється на labels, розширення на .txt."""
    parts = list(Path(image).parts)
    for i in range(len(parts) - 2, -1, -1):           # шукаємо останню папку images
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")

def read_labels(path, width, height, num_classes=None):
    """Читає файл розмітки. Повертає масив (n, 5): cls, x1, y1, x2, y2 у пікселях."""
    path = Path(path)
    if not path.is_file():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        try:
            values = [float(v) for v in parts]
        except ValueError:
            raise ValueError(f"{path}, рядок {number}: очікувалися числа")
        if len(values) < 5:
            raise ValueError(f"{path}, рядок {number}: потрібно щонайменше 5 значень")
        cls = int(values[0])
        if num_classes is not None and not 0 <= cls < num_classes:
            raise ValueError(f"{path}, рядок {number}: клас {cls} поза межами 0..{num_classes - 1}")
        if len(values) == 5:
            cx, cy, w, h = values[1:]
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:                                         # контур: x1 y1 x2 y2 ... -> найменша рамка
            xs, ys = values[1::2], values[2::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        rows.append([cls, x1 * width, y1 * height, x2 * width, y2 * height])
    return np.array(rows, dtype=np.float32).reshape(-1, 5)

def read_image(path):
    """Читає зображення (BGR). Працює зі шляхами, що містять кирилицю, на відміну від cv2.imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"Не вдалося прочитати зображення: {path}")
    return image

def iter_samples(images, num_classes=None):
    """Для кожного зображення віддає (шлях, кадр BGR, розмітка (n, 5) у пікселях)."""
    for image in images:
        frame = read_image(image)
        h, w = frame.shape[:2]
        yield image, frame, read_labels(label_path(image), w, h, num_classes)