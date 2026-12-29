"""
Детектор YOLO11 на NCNN.

NCNN, на відміну від ONNX Runtime, створений для мобільних і вбудованих процесорів
і добре використовує ARM (Raspberry Pi). Інтерфейс такий самий, як у OnnxDetector:

detect(frame) -> (dets, timings)
  dets: numpy (N, 6)  x1, y1, x2, y2, score, cls  (у пікселях вихідного кадру)
  timings: {"preprocess": мс, "inference": мс, "postprocess": мс}

Модель лежить у папці, яку створює експорт ultralytics:
  model.ncnn.param, model.ncnn.bin, metadata.yaml
Розмір входу в NCNN зафіксовано під час експорту, тому imgsz має збігатися з тим, що в metadata.yaml.
Підготовка кадру і розбір виходу взято з yolo_common.py, так само як у ONNX-детектора.
"""

import time
import numpy as np
from onboard.detectors.yolo_common import decode,preprocess
from onboard.security.model_loader import load_ncnn_model

class NcnnDetector:
    def __init__(self,model_dir,key=None, imgsz=640, conf=0.25, iou=0.45, threads=4):
        """model_dir: папка з моделлю NCNN. key: файл ключа (потрібен лише для зашифрованої моделі)."""
        import ncnn

        param, weights, meta = load_ncnn_model(model_dir, key)
        meta_size = meta.get("imgsz")
        if meta_size and int(meta_size[0]) != imgsz:
            raise ValueError(f"Модель експортовано для imgsz={meta_size[0]}, а запитано {imgsz}. "
                             f"Розмір входу NCNN змінити не можна, потрібен повторний експорт.")

        self._ncnn = ncnn
        # NCNN читає ваги прямо з цього буфера, тому до кінця роботи тримаємо на нього посилання
        self._weights = weights
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = threads
        if self.net.load_param_mem(param) != 0:
            raise RuntimeError("NCNN не зміг прочитати опис мережі (model.ncnn.param)")
        if self.net.load_model_mem(weights) not in (0, None):
            raise RuntimeError("NCNN не зміг прочитати ваги (model.ncnn.bin)")
        self.input_name = self.net.input_names()[0]
        self.output_name = self.net.output_names()[0]

        names = meta.get("names")
        self.names = [names[k] for k in sorted(names)] if names else None
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def detect(self, frame):
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = preprocess(frame, self.imgsz)
        t1 = time.perf_counter()
        # clone() робить копію даних, тому Mat не залежить від життя масиву blob
        with self.net.create_extractor() as ex:
            ex.input(self.input_name, self._ncnn.Mat(blob[0]).clone())
            ret, out = ex.extract(self.output_name)
            if ret != 0:
                raise RuntimeError(f"NCNN повернув помилку під час інференсу: {ret}")
            pred = np.array(out)  # (4 + nc, N), як у ONNX без осі пакета
        t2 = time.perf_counter()
        dets = decode(pred, scale, pad_x, pad_y, w, h, self.conf, self.iou)
        t3 = time.perf_counter()
        return dets, {
            "preprocess": (t1 - t0) * 1e3,
            "inference": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
        }