import argparse
import re
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.detectors.yolo_common import preprocess
from onboard.security.model_loader import encrypt_file
import onnx
from onnx import version_converter
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationMethod,CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}   # які файли вважаються зображеннями
MIN_OPSET = 13      # версія набору операцій ONNX; поканальне квантування працює з 13-ї


# ---------- калібрувальні дані ----------

def spread(items, num):
    """Вибирає num елементів зі списку на однаковій відстані один від одного.

    Так приклади охоплюють весь набір, а не лише його початок. Якщо елементів
    менше за num (або num <= 0), повертаються всі.
    """
    if num <= 0 or len(items) <= num:
        return list(items)
    idx = np.unique(np.linspace(0, len(items) - 1, num).astype(int))
    return [items[i] for i in idx]


def image_items(folder, num):
    """Повертає шляхи до num зображень із папки (підпапки не враховуються)."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"У папці немає зображень: {folder}")
    return spread(files, num)


def video_items(path, num):
    """Повертає num кадрів відео у вигляді пар (шлях до відео, номер кадру).

    Самі кадри тут не читаються, це відбувається пізніше по одному (економить пам'ять).
    """
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if total <= 0:
        raise ValueError(f"Не вдалося прочитати відео: {path}")
    return [(str(path), i) for i in spread(list(range(total)), num)]


def load_item(item):
    """Читає один калібрувальний кадр у форматі BGR.

    Елементом може бути готовий масив, пара (відео, номер кадру) або шлях до зображення.
    """
    if isinstance(item, np.ndarray):
        return item
    if isinstance(item, tuple):
        path, index = item
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)      # перейти до потрібного кадру
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Не вдалося прочитати кадр {index} з {path}")
        return frame
    # cv2.imread не відкриває шляхи з кирилицею на Windows, тому читаємо файл через numpy
    data = np.fromfile(str(item), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Не вдалося прочитати зображення: {item}")
    return frame


def make_reader(items, input_name, imgsz):
    """Створює «читача» калібрувальних даних у форматі, який вимагає onnxruntime.

    Бібліотека викликає get_next() доти, доки не отримає None. Кожен кадр проходить
    ту саму підготовку, що й під час роботи детектора (preprocess), і читається лише
    в момент запиту, тому в пам'яті одночасно лежить один кадр.
    """


    class Reader(CalibrationDataReader):
        def __init__(self):
            self.rewind()

        def get_next(self):
            item = next(self._it, None)
            if item is None:
                return None
            blob = preprocess(load_item(item), imgsz)[0]
            return {input_name: blob}

        def rewind(self):
            """Починає читання спочатку (деякі методи калібрування проходять дані двічі)."""
            self._it = iter(items)

    return Reader()


# ---------- вибір вузлів, що лишаються в FP32 ----------

def find_head_exclusions(model, quantize_inner=True):
    """Повертає імена вузлів голови Detect, які не можна квантувати.

    Голова в моделях Ultralytics має ім'я /model.N/, де N найбільший номер шару.
    У ній дві групи гілок: cv2.* (координати рамок) і cv3.* (класи). Їхні внутрішні
    згортки можна квантувати без шкоди. Вихідна частина (останні згортки гілок, DFL,
    Concat, Sigmoid) формує підсумковий тензор і лишається в FP32.
    Якщо quantize_inner=False, у FP32 лишається вся голова (точніше, але повільніше).
    Якщо імена вузлів не мають вигляду /model.N/, повертає порожній список.
    """
    numbers = [int(m.group(1)) for n in model.graph.node
               if (m := re.match(r"/model\.(\d+)/", n.name))]
    if not numbers:
        return []
    last = max(numbers)
    # внутрішні блоки гілок: /model.N/cv2.0/cv2.0.0/conv/..., /model.N/cv3.1/cv3.1.0/cv3.1.0.0/act/...
    inner = re.compile(rf"^/model\.{last}/cv[23]\.\d+/(cv[23]\.[\d.]+/)+(conv|act)/")
    return [n.name for n in model.graph.node
            if n.name.startswith(f"/model.{last}/")
            and not (quantize_inner and inner.match(n.name))]


# ---------- квантування ----------

def prepare_model(src, dst):
    """Готує модель до квантування і зберігає результат у dst.

    Якщо версія набору операцій (opset) нижча за MIN_OPSET, вона підвищується до 17,
    бо інакше поканальне квантування не спрацює. Потім виконується стандартна
    попередня обробка onnxruntime (виведення форм тензорів, спрощення графа).
    """
    model = onnx.load(str(src))
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=0)
    work = Path(dst).with_name("converted.onnx")
    if opset < MIN_OPSET:
        model = version_converter.convert_version(model, 17)
        onnx.save(model, str(work))
        src = work
    quant_pre_process(str(src), str(dst))


def quantize_model(src, dst, items, imgsz=640, keep_head_fp32=True, method="minmax",
                   per_channel=True, reduce_range=False, quantize_head_inner=True):
    """Квантує модель src у INT8 і зберігає її в dst. Повертає короткий підсумок (словник).

    items: калібрувальні дані (див. image_items і video_items).
    method: спосіб визначення діапазонів значень: minmax (за мінімумом і максимумом),
            percentile або entropy (відкидають поодинокі викиди, потребують більше пам'яті).
    keep_head_fp32: не квантувати вихідну частину голови (див. опис на початку файлу).
    per_channel: окрема шкала для кожного каналу ваг, точніше, ніж одна на весь шар.
    reduce_range: використовувати 7 біт замість 8 для активацій (для процесорів без VNNI).
    """
    methods = {"minmax": CalibrationMethod.MinMax,
               "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    if method not in methods:
        raise ValueError(f"Невідомий метод калібрування: {method}")
    if not items:
        raise ValueError("Немає калібрувальних даних")

    # проміжні файли лежать у тимчасовій папці й видаляються після квантування
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        prepared = Path(tmp) / "prepared.onnx"
        prepare_model(src, prepared)

        exclude = []
        if keep_head_fp32:
            exclude = find_head_exclusions(onnx.load(str(prepared)), quantize_head_inner)
            if not exclude:
                raise ValueError(
                    "Не вдалося знайти голову Detect за іменами вузлів (/model.N/...). "
                    "Модель має бути експортована з Ultralytics. "
                    "Параметр --quantize-all квантує все, але точність, імовірно, буде неприйнятною.")

        input_name = ort.InferenceSession(
            str(prepared), providers=["CPUExecutionProvider"]).get_inputs()[0].name
        quantize_static(
            str(prepared), str(dst), make_reader(items, input_name, imgsz),
            quant_format=QuantFormat.QDQ,          # формат із вставленими парами Quantize/Dequantize
            per_channel=per_channel,
            reduce_range=reduce_range,
            activation_type=QuantType.QUInt8,      # проміжні результати: беззнакові 8 біт
            weight_type=QuantType.QInt8,           # ваги: знакові 8 біт
            calibrate_method=methods[method],
            nodes_to_exclude=exclude,
        )

    size_in = Path(src).stat().st_size / 1e6
    size_out = Path(dst).stat().st_size / 1e6
    return {"size_fp32_mb": size_in, "size_int8_mb": size_out, "excluded_nodes": len(exclude),
            "calibration_items": len(items), "method": method}

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", help="модель ONNX FP32 (не зашифрована)")
    src = ap.add_mutually_exclusive_group(required=True)     # потрібне одне з двох джерел
    src.add_argument("--images", help="папка із зображеннями для калібрування")
    src.add_argument("--video", help="відео, з якого беруться кадри для калібрування")
    ap.add_argument("--num", type=int, default=100,
                    help="скільки зображень або кадрів використати (за замовчуванням 100)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", help="куди зберегти результат (за замовчуванням <модель>_int8.onnx)")
    ap.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax",
                    help="метод калібрування; percentile і entropy потребують більше пам'яті, "
                         "для них краще взяти 30-50 зображень")
    ap.add_argument("--reduce-range", action="store_true",
                    help="7-бітний діапазон активацій; допомагає, якщо INT8 дає хибні результати "
                         "на процесорах без VNNI")
    ap.add_argument("--whole-head-fp32", action="store_true",
                    help="залишити в FP32 усю голову Detect, а не лише її вихідну частину "
                         "(точніше, але повільніше)")
    ap.add_argument("--quantize-all", action="store_true",
                    help="квантувати також голову Detect (модель, швидше за все, перестане знаходити об'єкти)")
    ap.add_argument("--encrypt", metavar="KEY_FILE", help="додатково створити .onnx.enc")
    a = ap.parse_args()

    src_path = Path(a.onnx)
    dst_path = Path(a.out) if a.out else src_path.with_name(src_path.stem + "_int8.onnx")
    items = image_items(a.images, a.num) if a.images else video_items(a.video, a.num)
    print(f"Калібрувальних елементів: {len(items)}, метод: {a.method}")

    info = quantize_model(src_path, dst_path, items, imgsz=a.imgsz,
                          keep_head_fp32=not a.quantize_all, method=a.method,
                          reduce_range=a.reduce_range,
                          quantize_head_inner=not a.whole_head_fp32)
    print(f"Розмір: {info['size_fp32_mb']:.1f} МБ -> {info['size_int8_mb']:.1f} МБ "
          f"(у {info['size_fp32_mb'] / info['size_int8_mb']:.1f} раза менше)")
    print(f"Вузлів голови в FP32: {info['excluded_nodes']}")
    print("INT8:", dst_path)
    if a.encrypt:
        print("Зашифровано:", encrypt_file(dst_path, a.encrypt))

if __name__ == "__main__":
    main()