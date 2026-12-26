"""
Обгортка над C++ модулем mytracker (з папки cpp_tracker).
Надає пайплайну стандартний інтерфейс трекера: update, predict, reset
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cpp_tracker"))
import mytracker

class CppTracker:
    def __init__(self, **kwargs):
        self._t = mytracker.Tracker(**kwargs)

    def update(self, dets):
        return self._t.update(dets)

    def predict(self):
        return self._t.predict()

    def reset(self):
        self._t.reset()

    def copy(self):
        clone = CppTracker.__new__(CppTracker)
        clone._t = self._t.copy()
        return clone
