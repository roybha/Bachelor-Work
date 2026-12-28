"""
Спільні для всіх детекторів YOLO11 функції: підготовка кадру і розбір виходу моделі.

Детектори на ONNX Runtime та NCNN відрізняються лише тим, чим виконується мережа.
Підготовка кадру і розбір результату в них однакові, тому код винесено сюди.
Тому різниця між форматами моделей (FP32, INT8, NCNN) залежить лише від самих моделей.
"""

import cv2
import numpy as np

# колір полів навколо кадру (як у Ultralytics)
PAD_VALUE = 114


def preprocess(frame, imgsz):
    """Готує кадр BGR до подачі в мережу.

    Кадр зменшується до imgsz по більшій стороні зі збереженням пропорцій, а решта
    квадрата заповнюється сірим кольором (letterbox). Далі BGR переходить у RGB,
    пікселі діляться на 255, форма масиву стає (1, 3, imgsz, imgsz).

    Повертає (blob, scale, pad_x, pad_y). Три останні значення потрібні, щоб після
    інференсу повернути координати рамок у систему вихідного кадру.
    """
    h, w = frame.shape[:2]
    scale = imgsz / max(h, w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (nw, nh))
    pad_x = (imgsz - nw) // 2
    pad_y = (imgsz - nh) // 2
    canvas = np.full((imgsz, imgsz, 3), PAD_VALUE, dtype=np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    blob = canvas[:, :, ::-1].transpose((2, 0, 1))          # BGR -> RGB, HWC -> CHW
    blob = np.ascontiguousarray(blob[None], dtype=np.float32) / 255.0
    return blob, scale, pad_x, pad_y


def decode(pred, scale, pad_x, pad_y, w, h, conf, iou):
    """Перетворює вихід YOLO11 на масив детекцій.

    pred має форму (4 + nc, N): чотири координати (cx, cy, ширина, висота в системі
    квадрата imgsz) і оцінки nc класів. Для imgsz=640 N дорівнює 8400.
    Таку форму повертають ONNX Runtime (без осі пакета) і NCNN.

    w, h: розміри вихідного кадру. Повертає масив (K, 6): x1, y1, x2, y2, score, cls
    у пікселях вихідного кадру. Якщо об'єктів немає, форма (0, 6).
    """
    pred = pred.T                                    # (N, 4 + nc)
    scores_all = pred[:, 4:]
    cls = scores_all.argmax(axis=1)                  # клас з найвищою оцінкою
    score = scores_all.max(axis=1)
    keep = score >= conf                             # відсікаємо слабкі кандидати
    pred, cls, score = pred[keep], cls[keep], score[keep]
    if len(pred) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    # центр і розмір рамки -> кути, потім назад у координати вихідного кадру
    cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = (cx - bw / 2 - pad_x) / scale
    y1 = (cy - bh / 2 - pad_y) / scale
    x2 = (cx + bw / 2 - pad_x) / scale
    y2 = (cy + bh / 2 - pad_y) / scale
    x1, x2 = np.clip(x1, 0, w), np.clip(x2, 0, w)    # рамка не виходить за межі кадру
    y1, y2 = np.clip(y1, 0, h), np.clip(y2, 0, h)

    # NMS окремо для кожного класу: рамки різних класів зсуваються по x так далеко,
    # що не перекриваються, тому не впливають одна на одну
    shift = cls * 10000.0
    boxes = np.stack([x1 + shift, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), conf, iou)
    idx = np.array(idx).flatten().astype(int)
    return np.stack([x1, y1, x2, y2, score, cls], axis=1)[idx].astype(np.float32)