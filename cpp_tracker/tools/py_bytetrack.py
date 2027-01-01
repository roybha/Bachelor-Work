"""
Трекер ByteTrack на чистому Python: та сама логіка, що й у C++ модулі mytracker.

Призначення: показати, наскільки C++ швидший за еквівалентну реалізацію на Python
(див. bench_tracker_speed.py), і перевірити, що обидві реалізації дають однакові треки.
У роботі комплексу цей файл не використовується.

Реалізація повторює C++ крок за кроком (src/tracker.cpp, src/kalman.cpp, src/assignment.cpp):
  - фільтр Калмана зі сталою швидкістю окремо для cx, cy, a (співвідношення сторін), h (висота);
  - двоетапне зіставлення за відстанню 1 - IoU * score (спершу впевнені детекції, потім слабкі);
  - угорський алгоритм (такий самий, як у assignment.cpp);
  - життєвий цикл треків: підтвердження, втрата, видалення через buffer кадрів.
Це пряме перенесення коду, а не оптимізована реалізація: для кожного треку окремі об'єкти
й цикли Python. Швидкість реальних Python-трекерів (наприклад, з векторизацією numpy) може бути вищою.

Інтерфейс збігається з mytracker.Tracker: update(dets (N, 6)) і predict() повертають масив (M, 7)
з рядками id, x1, y1, x2, y2, score, cls; є reset() і copy().

Параметр assign="scipy" замінює власний угорський алгоритм на scipy.optimize.linear_sum_assignment
(це типовий вибір Python-трекерів). Пари при цьому можуть відрізнятися від C++ лише у випадках
з однаковою ціною, тому для перевірки збігу використовується assign="own".
"""

import copy
import numpy as np

POS_WEIGHT = 1.0 / 20
VEL_WEIGHT = 1.0 / 160

TRACKED, LOST, REMOVED = 0, 1, 2

class Kalman1D:
    """Фільтр для одного числа: значення pos і швидкість vel та матриця невпевненості 2x2."""
    __slots__ = ("pos", "vel", "p_pp", "p_pv", "p_vp", "p_vv")

    def __init__(self, z, pos_std, vel_std):
        self.pos = z
        self.vel = 0.0
        self.p_pp = pos_std * pos_std
        self.p_pv = 0.0
        self.p_vp = 0.0
        self.p_vv = vel_std * vel_std

    def predict(self, pos_noise_std, vel_noise_std):
        self.pos = self.pos + self.vel
        new_pp = self.p_pp + self.p_pv + self.p_vp + self.p_vv + pos_noise_std * pos_noise_std
        new_pv = self.p_pv + self.p_vv
        new_vp = self.p_vp + self.p_vv
        new_vv = self.p_vv + vel_noise_std * vel_noise_std
        self.p_pp, self.p_pv, self.p_vp, self.p_vv = new_pp, new_pv, new_vp, new_vv

    def update(self, z, meas_noise_std):
        s = self.p_pp + meas_noise_std * meas_noise_std
        k_pos = self.p_pp / s
        k_vel = self.p_vp / s
        innovation = z - self.pos
        self.pos = self.pos + k_pos * innovation
        self.vel = self.vel + k_vel * innovation
        new_pp = self.p_pp - k_pos * self.p_pp
        new_pv = self.p_pv - k_pos * self.p_vp
        new_vp = self.p_vp - k_vel * self.p_pp
        new_vv = self.p_vv - k_vel * self.p_vp
        self.p_pp, self.p_pv, self.p_vp, self.p_vv = new_pp, new_pv, new_vp, new_vv

def box_to_numbers(x1, y1, x2, y2):
    """Рамка -> (cx, cy, a, h), де a = ширина / висота."""
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2
    cy = y1 + h / 2
    if h < 1e-6:
        h = 1e-6
    return cx, cy, w / h, h

class BoxKalman:
    """Фільтр для всієї рамки: чотири незалежні Kalman1D."""
    __slots__ = ("cx", "cy", "a", "h")

    def __init__(self, x1, y1, x2, y2):
        cx, cy, a, h = box_to_numbers(x1, y1, x2, y2)
        pos_std = 2 * POS_WEIGHT * h
        vel_std = 10 * VEL_WEIGHT * h
        self.cx = Kalman1D(cx, pos_std, vel_std)
        self.cy = Kalman1D(cy, pos_std, vel_std)
        self.h = Kalman1D(h, pos_std, vel_std)
        self.a = Kalman1D(a, 1e-2, 1e-5)

    def predict(self):
        pos_noise = POS_WEIGHT * self.h.pos
        vel_noise = VEL_WEIGHT * self.h.pos
        self.cx.predict(pos_noise, vel_noise)
        self.cy.predict(pos_noise, vel_noise)
        self.h.predict(pos_noise, vel_noise)
        self.a.predict(1e-2, 1e-5)

    def update(self, x1, y1, x2, y2):
        cx, cy, a, h = box_to_numbers(x1, y1, x2, y2)
        meas_noise = POS_WEIGHT * self.h.pos          # довіра до детекції від висоти ДО оновлення
        self.cx.update(cx, meas_noise)
        self.cy.update(cy, meas_noise)
        self.h.update(h, meas_noise)
        self.a.update(a, 1e-1)

    def box(self):
        """Поточна оцінка рамки як float32 (x1, y1, x2, y2), як у C++."""
        w = self.a.pos * self.h.pos
        return (np.float32(self.cx.pos - w / 2), np.float32(self.cy.pos - self.h.pos / 2),
                np.float32(self.cx.pos + w / 2), np.float32(self.cy.pos + self.h.pos / 2))

class Track:
    __slots__ = ("id", "kf", "state", "confirmed", "score", "cls", "last_frame")

def iou_matrix(boxes_a, boxes_b):
    """IoU між усіма парами рамок у float32 (як у C++): (len(a), len(b))."""
    a = np.asarray(boxes_a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(-1, 4)
    left = np.maximum(a[:, None, 0], b[None, :, 0])
    top = np.maximum(a[:, None, 1], b[None, :, 1])
    right = np.minimum(a[:, None, 2], b[None, :, 2])
    bottom = np.minimum(a[:, None, 3], b[None, :, 3])
    inter_w = right - left
    inter_h = bottom - top
    inter = np.where((inter_w > 0) & (inter_h > 0), inter_w * inter_h, np.float32(0))

    def area(x):
        w = x[:, 2] - x[:, 0]
        h = x[:, 3] - x[:, 1]
        return np.where((w > 0) & (h > 0), w * h, np.float32(0))
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where((inter > 0) & (union > 0), inter / np.where(union > 0, union, np.float32(1)),
                    np.float32(0))

def hungarian(a, n, m):
    """Угорський алгоритм для n <= m, як у assignment.cpp. Повертає для кожного рядка номер стовпця."""
    big = 1e18
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [big] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = big
            j1 = 0
            row = a[i0 - 1]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col

def solve_assignment(cost, max_cost, method="own"):
    """Підбір пар з найменшою сумою цін. Пари дорожчі за max_cost відкидаються.

    cost: список списків (рядки = треки, стовпці = детекції). Повертає список: для кожного
    рядка номер стовпця або -1.
    """
    n = len(cost)
    if n == 0:
        return []
    m = len(cost[0])
    if m == 0:
        return [-1] * n
    capped = [[min(c, max_cost) for c in row] for row in cost]
    if method == "scipy":
        from scipy.optimize import linear_sum_assignment
        rows, cols = linear_sum_assignment(np.array(capped))
        row_to_col = [-1] * n
        for r, c in zip(rows, cols):
            row_to_col[r] = int(c)
    elif n <= m:
        row_to_col = hungarian(capped, n, m)
    else:
        flipped = [[capped[i][j] for i in range(n)] for j in range(m)]
        col_to_row = hungarian(flipped, m, n)
        row_to_col = [-1] * n
        for j in range(m):
            if col_to_row[j] >= 0:
                row_to_col[col_to_row[j]] = j
    for i in range(n):
        j = row_to_col[i]
        if j >= 0 and cost[i][j] > max_cost:
            row_to_col[i] = -1
    return row_to_col

class PyTracker:
    def __init__(self, high_thresh=0.5, low_thresh=0.1, match_dist=0.8, buffer=30, assign="own"):
        if assign not in ("own", "scipy"):
            raise ValueError("assign має бути own або scipy")
        self.high_thresh = np.float32(high_thresh)
        self.low_thresh = np.float32(low_thresh)
        self.match_dist = match_dist
        self.buffer = buffer
        self.assign = assign
        self.reset()

    def reset(self):
        self.tracks = []
        self.frame = 0
        self.next_id = 1

    def copy(self):
        return copy.deepcopy(self)

    # допоміжні кроки
    def _match(self, track_idx, dets, det_idx, max_dist, use_score):
        """Для кожного треку з track_idx: позиція в det_idx або -1."""
        if not track_idx:
            return []
        if not det_idx:
            return [-1] * len(track_idx)
        boxes = [self.tracks[i].kf.box() for i in track_idx]
        overlap = iou_matrix(boxes, dets[det_idx, :4])
        if use_score:
            overlap = overlap * dets[det_idx, 4][None, :]
        cost = (1.0 - overlap.astype(np.float64)).tolist()
        return solve_assignment(cost, max_dist, self.assign)

    def _start_track(self, det):
        t = Track()
        t.id = self.next_id
        self.next_id += 1
        t.kf = BoxKalman(float(det[0]), float(det[1]), float(det[2]), float(det[3]))
        t.state = TRACKED
        t.confirmed = self.frame == 1
        t.score = det[4]
        t.cls = int(det[5])
        t.last_frame = self.frame
        self.tracks.append(t)

    def _apply(self, track, det):
        track.kf.update(float(det[0]), float(det[1]), float(det[2]), float(det[3]))
        track.state = TRACKED
        track.confirmed = True
        track.score = det[4]
        track.cls = int(det[5])
        track.last_frame = self.frame

    def _predict_all(self):
        for t in self.tracks:
            if t.state != TRACKED:
                t.kf.h.vel = 0.0
            t.kf.predict()

    def _remove_old(self):
        alive = []
        for t in self.tracks:
            if t.state == LOST and self.frame - t.last_frame > self.buffer:
                t.state = REMOVED
            if t.state != REMOVED:
                alive.append(t)
        self.tracks = alive

    def _output(self):
        rows = [[t.id, *t.kf.box(), t.score, t.cls] for t in self.tracks
                if t.state == TRACKED and t.confirmed]
        return np.array(rows, dtype=np.float32).reshape(-1, 7)

    # інтерфейс
    def update(self, dets):
        dets = np.asarray(dets, dtype=np.float32).reshape(-1, 6)
        self.frame += 1
        self._predict_all()

        high = [j for j in range(len(dets)) if dets[j, 4] >= self.high_thresh]
        low = [j for j in range(len(dets))
               if dets[j, 4] < self.high_thresh and dets[j, 4] > self.low_thresh]

        main_tracks, new_tracks = [], []
        for i, t in enumerate(self.tracks):
            if t.state == TRACKED and not t.confirmed:
                new_tracks.append(i)
            else:
                main_tracks.append(i)

        match1 = self._match(main_tracks, dets, high, self.match_dist, True)
        high_used = [False] * len(high)
        unmatched = []
        for k, i in enumerate(main_tracks):
            track = self.tracks[i]
            if match1[k] >= 0:
                self._apply(track, dets[high[match1[k]]])
                high_used[match1[k]] = True
            elif track.state == TRACKED:
                unmatched.append(i)

        match2 = self._match(unmatched, dets, low, 0.5, False)
        for k, i in enumerate(unmatched):
            track = self.tracks[i]
            if match2[k] >= 0:
                self._apply(track, dets[low[match2[k]]])
            else:
                track.state = LOST

        high_left = [high[k] for k in range(len(high)) if not high_used[k]]
        match3 = self._match(new_tracks, dets, high_left, 0.7, True)
        left_used = [False] * len(high_left)
        for k, i in enumerate(new_tracks):
            track = self.tracks[i]
            if match3[k] >= 0:
                self._apply(track, dets[high_left[match3[k]]])
                left_used[match3[k]] = True
            else:
                track.state = REMOVED

        start_score = self.high_thresh + np.float32(0.1)
        for k, j in enumerate(high_left):
            if not left_used[k] and dets[j, 4] >= start_score:
                self._start_track(dets[j])

        self._remove_old()
        return self._output()

    def predict(self):
        self.frame += 1
        self._predict_all()
        self._remove_old()
        return self._output()
