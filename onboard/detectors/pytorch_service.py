"""
Детектор YOLO11 на PyTorch (еталон для ПК).

Модель у форматі .pt запускається самою бібліотекою ultralytics, з її власними
підготовкою кадру, інференсом і NMS. Цей детектор не використовує yolo_common.py,
тому він незалежний від решти коду. Його результати показують, яку точність має
модель до конвертації, і з ним порівнюються ONNX (FP32, INT8) та NCNN.

Детектор призначений лише для ПК. На Raspberry Pi бібліотека ultralytics не встановлюється.

Інтерфейс такий самий, як в інших детекторів:

detect(frame) -> (dets, timings)
  dets: numpy (N, 6)  x1, y1, x2, y2, score, cls  (у пікселях вихідного кадру)
  timings: {"preprocess": мс, "inference": мс, "postprocess": мс}
"""

import numpy as np

class PyTorchDetector:
    def __init__(self, model_path, imgsz=640,conf=0.25,iou=0.45, threads=4,device='cpu'):
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise ImportError(
                "Для PyTorchDetector потрібна бібліотека ultralytics "
                "(pip install -r requirements-pc.txt). "
                "На Raspberry Pi цей детектор не використовується."
            ) from error
        import torch
        torch.set_num_threads(threads)
        self.model = YOLO(str(model_path))
        names = self.model.names
        self.names = [names[k] for k in sorted(names)]
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, frame):
        result = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            dets = np.zeros((0, 6), dtype=np.float32)
        else:
            dets = np.concatenate([boxes.xyxy.cpu().numpy(),
                                   boxes.conf.cpu().numpy()[:, None],
                                   boxes.cls.cpu().numpy()[:, None]], axis=1).astype(np.float32)
        speed = result.speed  # час етапів у мілісекундах
        return dets, {"preprocess": float(speed["preprocess"]),
                      "inference": float(speed["inference"]),
                      "postprocess": float(speed["postprocess"])}