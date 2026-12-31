"""
Метрики точності детекції: precision, recall, AP по класах, mAP@0.5 і mAP@0.5:0.95.

Розрахунок повторює метод бібліотеки ultralytics (він, у свою чергу, повторює COCO),
тому числа можна порівнювати з тими, що друкує `yolo val`:

1. Детекція вважається правильною (TP) для порога IoU, якщо вона перекривається з ще
   не зайнятим об'єктом розмітки того самого класу не менше за цей поріг. Один об'єкт
   розмітки може бути зіставлений лише з однією детекцією. Решта детекцій є хибними (FP).
   Перевірка робиться для 10 порогів: 0.50, 0.55, ..., 0.95.
2. Для кожного класу детекції сортуються за впевненістю від більшої до меншої. Після кожної
   детекції рахуються precision (частка правильних серед усіх виданих) і recall
   (частка знайдених об'єктів розмітки). Так виходить крива precision-recall.
3. AP (Average Precision) це площа під цією кривою (101-точкова лінійна інтерполяція
   з правилом трапецій, як в ultralytics).
   AP@0.5 береться для порога 0.5, а AP@0.5:0.95 це середнє по десяти порогах.
   mAP це середнє AP по класах, які є в розмітці.
4. Підсумкові precision і recall беруться при порозі впевненості, на якому
   середній F1 найбільший.

Для коректних кривих детектор слід запускати з дуже низьким порогом впевненості (0.001).

Детекції мають формат (N, 6): x1, y1, x2, y2, score, cls. Розмітка (n, 5): cls, x1, y1, x2, y2.
"""
import numpy as np
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
EPS = 1e-16

def box_iou(a, b):
    """Матриця IoU між рамками a (n, 4) і b (m, 4) формату x1, y1, x2, y2. Результат (n, m)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + EPS)

def match_predictions(pred_cls, gt_cls, iou, thresholds=IOU_THRESHOLDS):
    """Визначає, які детекції правильні для кожного порога IoU.

    pred_cls (N,), gt_cls (M,), iou (M, N): IoU кожного об'єкта розмітки з кожною детекцією.
    Повертає булеву матрицю (N, число порогів): True, якщо детекція правильна.
    """
    tp = np.zeros((len(pred_cls), len(thresholds)), dtype=bool)
    if len(pred_cls) == 0 or len(gt_cls) == 0:
        return tp
    same_class = gt_cls[:, None] == pred_cls[None, :]
    iou = iou * same_class                            # різні класи не можуть збігатися
    for i, thr in enumerate(thresholds):
        gt_idx, pred_idx = np.nonzero(iou >= thr)
        if len(gt_idx) == 0:
            continue
        pairs = np.stack([gt_idx, pred_idx, iou[gt_idx, pred_idx]], axis=1)
        if len(pairs) > 1:
            # пари з більшим IoU мають пріоритет; кожна детекція і кожен об'єкт беруть участь один раз
            pairs = pairs[pairs[:, 2].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
            pairs = pairs[pairs[:, 2].argsort()[::-1]]
            pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        tp[pairs[:, 1].astype(int), i] = True
    return tp

def compute_ap(recall, precision):
    """Площа під кривою precision-recall за 101 точкою (0, 0.01, ..., 1), як в ultralytics.

    Додає граничні точки (0, 1) і (1, 0), будує огинаючу precision, виконує
    лінійну інтерполяцію та інтегрує правилом трапецій (без залежності від ultralytics).
    """
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapezoid(np.interp(x, mrec, mpre), x))

def smooth(y, fraction=0.1):
    """Згладжування рухомим середнім (щоб максимум F1 не залежав від випадкових стрибків)."""
    width = round(len(y) * fraction * 2) // 2 + 1
    pad = np.ones(width // 2)
    padded = np.concatenate((pad * y[0], y, pad * y[-1]), 0)
    return np.convolve(padded, np.ones(width) / width, mode="valid")

def ap_per_class(tp, conf, pred_cls, target_cls):
    """AP, precision і recall по класах.

    tp (N, 10): правильність кожної детекції для 10 порогів IoU; conf (N,); pred_cls (N,);
    target_cls (M,): класи всіх об'єктів розмітки.
    Повертає словник:
      classes  класи, що є в розмітці (відсортовані)
      n_gt     кількість об'єктів розмітки в кожному з них
      ap       (число класів, 10): AP для кожного порога IoU
      p, r, f1 значення при порозі впевненості з найбільшим середнім F1
      conf_best цей поріг
    """
    classes, n_gt = np.unique(target_cls, return_counts=True)
    nc, n_thr = len(classes), len(IOU_THRESHOLDS)
    px = np.linspace(0, 1, 1000)
    ap = np.zeros((nc, n_thr))
    p_curve, r_curve = np.zeros((nc, 1000)), np.zeros((nc, 1000))
    for ci, c in enumerate(classes):
        idx = np.flatnonzero(pred_cls == c)
        if idx.size == 0:
            continue                                  # детекцій цього класу немає: AP = 0
        idx = idx[np.argsort(-conf[idx], kind="stable")]       # від більшої впевненості до меншої
        ranks = np.arange(1, idx.size + 1)
        for j in range(n_thr):
            tpc = tp[idx, j].cumsum()
            recall, precision = tpc / n_gt[ci], tpc / ranks
            ap[ci, j] = compute_ap(recall, precision)
            if j == 0:
                r_curve[ci] = np.interp(-px, -conf[idx], recall, left=0)
                p_curve[ci] = np.interp(-px, -conf[idx], precision, left=1)
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + EPS)
    best = smooth(f1_curve.mean(0), 0.1).argmax() if nc else 0
    return {"classes": classes, "n_gt": n_gt, "ap": ap,
            "p": p_curve[:, best], "r": r_curve[:, best], "f1": f1_curve[:, best],
            "conf_best": float(px[best])}

def threshold_sweep(tp, conf, pred_cls, target_cls, thresholds):
    """Як змінюються precision і recall, якщо приймати лише детекції з впевненістю не нижче порога.

    Рахується для IoU 0.5 по всіх класах разом. Повертає список словників:
    conf, tp, fp, fn, precision, recall, f1 (по одному на кожен поріг).
    Правильність детекцій береться з початкового зіставлення (зроблено з порогом 0.001),
    так само, як це робить ultralytics для кривих P/R/F1.
    """
    n_gt = len(target_cls)
    rows = []
    for t in thresholds:
        keep = conf >= t
        hits = int(tp[keep, 0].sum())
        false_pos = int(keep.sum()) - hits
        precision = hits / (hits + false_pos) if hits + false_pos else 1.0
        recall = hits / n_gt if n_gt else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"conf": float(t), "tp": hits, "fp": false_pos, "fn": n_gt - hits,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows


def recommend_threshold(rows, min_precision=None):
    """Вибирає поріг впевненості з результатів threshold_sweep.

    Без обмеження це поріг з найбільшим F1. З min_precision це найнижчий поріг,
    при якому precision не менша за задану (тобто з найбільшим recall за цієї умови).
    Якщо жоден поріг не підходить, повертає None.
    """
    if min_precision is None:
        return max(rows, key=lambda r: r["f1"]) if rows else None
    ok = [r for r in rows if r["precision"] >= min_precision and r["tp"] > 0]
    return min(ok, key=lambda r: r["conf"]) if ok else None

class Accumulator:
    """Накопичує результати по зображеннях і рахує підсумкові метрики.

    Для кожного зображення викликається add(dets, gt), після останнього compute().
    """
    def __init__(self):
        self._tp, self._conf, self._cls, self._target = [], [], [], []
        self.images = 0

    def add(self, dets, gt):
        dets = np.asarray(dets, dtype=np.float64).reshape(-1, 6)
        gt = np.asarray(gt, dtype=np.float64).reshape(-1, 5)
        iou = box_iou(gt[:, 1:], dets[:, :4])
        self._tp.append(match_predictions(dets[:, 5], gt[:, 0], iou))
        self._conf.append(dets[:, 4])
        self._cls.append(dets[:, 5])
        self._target.append(gt[:, 0])
        self.images += 1

    def arrays(self):
        """Усі накопичені дані одним набором масивів: tp, conf, pred_cls, target_cls."""
        join = lambda parts, shape: np.concatenate(parts) if parts else np.zeros(shape)
        tp = np.concatenate(self._tp) if self._tp else np.zeros((0, len(IOU_THRESHOLDS)), bool)
        return tp, join(self._conf, 0), join(self._cls, 0), join(self._target, 0)

    def compute(self):
        """Повертає словник метрик:
        map50, map (mAP@0.5:0.95), precision, recall, conf_best, images, objects,
        per_class: {клас: {ap50, ap, precision, recall, n_gt}}
        """
        tp, conf, pred_cls, target_cls = self.arrays()
        if len(target_cls) == 0:
            raise ValueError("У розмітці немає жодного об'єкта, метрики порахувати неможливо")
        r = ap_per_class(tp, conf, pred_cls, target_cls)
        per_class = {int(c): {"ap50": float(r["ap"][i, 0]), "ap": float(r["ap"][i].mean()),
                              "precision": float(r["p"][i]), "recall": float(r["r"][i]),
                              "n_gt": int(r["n_gt"][i])}
                     for i, c in enumerate(r["classes"])}
        return {"map50": float(r["ap"][:, 0].mean()), "map": float(r["ap"].mean()),
                "precision": float(r["p"].mean()), "recall": float(r["r"].mean()),
                "conf_best": r["conf_best"], "images": self.images,
                "objects": int(len(target_cls)), "per_class": per_class}
