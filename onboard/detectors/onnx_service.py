"""
Детектор YOLO11 на ONNX Runtime.

detect(frame) -> (dets, timings)
  dets: numpy (N, 6)  x1, y1, x2, y2, score, cls  (у пікселях вихідного кадру)
  timings: {"preprocess": мс, "inference": мс, "postprocess": мс}
Формат dets такий самий, як вхід у трекер.

Підготовка кадру і розбір виходу моделі знаходяться в yolo_common.py
і використовуються також детектором NCNN.
"""

import ast
import time
import onnxruntime as ort
from onboard.detectors.yolo_common import decode, preprocess

class OnnxDetector:
    def __init__(self, model, imgsz=640, conf=0.25, iou=0.45, threads=4):
        """model: шлях до .onnx АБО bytes (щоб вантажити з пам'яті)"""
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.names = self._read_names()
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def _read_names(self):
        """Назви класів із метаданих ONNX (їх записує ultralytics під час експорту) або None."""
        try:
            text = self.session.get_modelmeta().custom_metadata_map["names"]
            names = ast.literal_eval(text)           # рядок виду {0: 'Artillery', ...}
            return [names[k] for k in sorted(names)]
        except (KeyError, ValueError, SyntaxError):
            return None

    def detect(self, frame):
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = preprocess(frame, self.imgsz)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: blob})
        t2 = time.perf_counter()
        dets = decode(out[0][0], scale, pad_x, pad_y, w, h, self.conf, self.iou)
        t3 = time.perf_counter()
        return dets, {
            "preprocess": (t1 - t0) * 1e3,
            "inference": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
        }