"""
    Читання джерела кадрів (відеофайлу) і передає в пайплайн
"""

import cv2

class VideoFileSource:
    def __init__(self, path, max_frames=None):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise IOError(f"Не вдалося відкрити відео: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.max_frames = max_frames

    def frames(self):
        n = 0
        while self.max_frames is None or n < self.max_frames:
            ok, frame = self.cap.read()
            if not ok:
                break
            n += 1
            yield frame
        self.cap.release()