"""
Детектор YOLO11 на ONNX Runtime.

detect(frame) -> (dets, timings)
  dets: numpy (N, 6)  x1, y1, x2, y2, score, cls  (у пікселях вихідного кадру)
  timings: {"preprocess": мс, "inference": мс, "postprocess": мс}
Формат dets такий самий, як вхід у трекер.
"""

import time
import cv2
import numpy as np
import onnxruntime as ort

class OnnxDetector:
    def __init__(self, model, imgsz=640, conf=0.25, iou=0.45, threads=4):
        """model: шлях до .onnx АБО bytes (щоб вантажити з пам'яті)"""
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            model, opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def _preprocess(self, frame):
        h, w = frame.shape[:2]
        scale = self.imgsz / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        resized = cv2.resize(frame, (nw, nh))
        pad_x = (self.imgsz - nw) // 2
        pad_y = (self.imgsz - nh) // 2
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
        blob = canvas[:, :, ::-1].transpose((2, 0, 1)) # BGR->RGB, HWC->CHW
        blob = np.ascontiguousarray(blob[None], dtype=np.float32) / 255.0
        return blob, scale, pad_x, pad_y

    def _postprocess(self, out, scale, pad_x, pad_y, w, h):
        pred = out[0] [0].T     # (8400, 4+класи)
        scores_all = pred[:,4:]
        cls = scores_all.argmax(axis=1)
        score = scores_all.max(axis=1)
        keep = score >= self.conf
        pred, cls, score = pred[keep], cls[keep], score[keep]
        if len(pred) == 0:
            return np.zeros((0, 6), dtype=np.float32)

        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = (cx - bw / 2 - pad_x) / scale
        y1 = (cy - bh / 2 - pad_y) / scale
        x2 = (cx + bw / 2 - pad_x) / scale
        y2 = (cy + bh / 2 - pad_y) / scale
        x1, x2 = np.clip(x1, 0, w), np.clip(x2, 0, w)
        y1, y2 = np.clip(y1, 0, h), np.clip(y2, 0, h)

        # NMS окремо для кожного класу: зсуваємо рамки різних класів подалі одна від одної
        shift = cls * 10000.0
        boxes = np.stack([x1 + shift, y1, x2 - x1, y2 - y1], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), self.conf, self.iou)
        idx = np.array(idx).flatten().astype(int)
        return np.stack([x1, y1, x2, y2, score, cls], axis=1)[idx].astype(np.float32)

    def detect(self, frame):
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        blob, scale, pad_x, pad_y = self._preprocess(frame)
        t1 = time.perf_counter()
        out = self.session.run(None, {self.input_name: blob})
        t2 = time.perf_counter()
        dets = self._postprocess(out, scale, pad_x, pad_y, w, h)
        t3 = time.perf_counter()
        return dets, {
            "preprocess": (t1 -t0) * 1e3,
            "inference": (t2 - t1) * 1e3,
            "postprocess": (t3 - t2) * 1e3,
        }