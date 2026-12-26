"""
Згладжування затримки детектора для асинхронного режиму.

У чому суть: поки детектор думає над кадром k, відео вже встигає піти вперед
на lag кадрів (до кадру i = k + lag). Якщо просто віддати ці старі рамки
трекеру як свіжі, рухомий об'єкт на екрані різко "відстрибне" назад у часі.

Як це вирішуємо — тримаємо два окремі стани трекера:
  * base (основний) — живе строго за реальними детекціями, по порядку кадрів.
    Між результатами він робить predict() по проміжних кадрах, тож рамки
    від детектора завжди зіставляються з треками на тому ж самому кадрі k.
  * probe (для виводу) — копія base, яку ми проганяємо вперед через predict()
    аж до поточного кадру i. Саме ці координати показуємо користувачу.
    Усе, що відбувається з probe, на base ніяк не впливає.

Від трекера потрібні три методи: update(), predict() і copy() (як у CppTracker).
"""

import numpy as np

EMPTY = np.zeros((0, 7), dtype=np.float32)

class DelayCompensator:
    def __init__(self, tracker):
        self._base = tracker
        self._base_frame = None
        self._probe = None
        self._probe_frame = None
        self._probe_tracks = EMPTY

    @property
    def base_frame(self):
        return self._base_frame

    def apply(self, det_frame, dets):
        if self._base_frame is not None:
            if det_frame <= self._base_frame:
                raise ValueError(f"Результат для кадру {det_frame} прийшов після кадру {self._base_frame}")
            for i in range(det_frame - self._base_frame - 1):
                self._base.predict()
        tracks = self._base.update(dets)
        self._base_frame = det_frame
        self._probe = self._base.copy()
        self._probe_frame = det_frame
        self._probe_tracks = tracks

    def tracks_at(self, frame):
        """Треки доведені до кадру frame. Кадри в запитах не мають зменшуватися"""
        if self.base_frame is None:
            return EMPTY
        if frame < self._probe_frame:
            raise ValueError(f"Кадр {frame} раніше за вже показаний {self._probe_frame}")
        while self._probe_frame < frame:
            self._probe_tracks = self._probe.predict()
            self._probe_frame += 1
        return self._probe_tracks

    def reset(self):
        self._base.reset()
        self._base_frame = None
        self._probe = None
        self._probe_frame = None
        self._probe_tracks = EMPTY