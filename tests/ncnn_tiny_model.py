"""
Мінімальна тестова модель у форматі NCNN для перевірки пайплайна без ваг YOLO.

Шар Convolution 1x1 перетворює вхід RGB (3, 16, 16) у (6, 16, 16), а Reshape
розгортає сітку 16x16 у (6, 256) — це 256 кандидатів по 6 чисел: [cx, cy, w, h, s0, s1].
Формат збігається з YOLO11 (4 + nc, N_кандидатів).

У вагах занулено все, крім зв'язків R -> s0 і B -> s1:
  - рамка не залежить від входу і завжди дорівнює (cx=8, cy=8, w=4, h=4);
  - оцінки класів (для входів у [0, 1]): s0 = 0.9 * R, s1 = 0.9 * B.

На однотонному червоному кадрі після NMS лишається 1 детекція класу 0,
на синьому — 1 детекція класу 1, на чорному — жодної.
"""

import struct
import numpy as np
from pathlib import Path

SIZE = 16
NAMES = ["red_thing", "blue_thing"]

# Заголовок NCNN (магічне число, 3 шари і 3 блоби): Input -> Convolution -> Reshape (вихід 6x256)
PARAM = """7767517
3 3
Input            in0   0 1 in0 0=16 1=16 2=3
Convolution      conv  1 1 in0 conv0 0=6 1=1 5=1 6=18
Reshape          rs    1 1 conv0 out0 0=256 1=6 2=-233
"""

METADATA = """description: tiny test model
imgsz:
- 16
- 16
names:
  0: red_thing
  1: blue_thing
"""


def tiny_weights():
    """Формує вміст model.ncnn.bin: тег float32 (0), ваги згортки (6x3) та зсуви (6)."""
    w = np.zeros((6, 3), dtype=np.float32)
    w[4, 0] = 0.9  # клас 0 залежить від каналу R (RGB, індекс 0)
    w[5, 2] = 0.9  # клас 1 залежить від каналу B (RGB, індекс 2)
    b = np.array([8, 8, 4, 4, 0, 0], dtype=np.float32)  # [cx, cy, w, h, score_0, score_1]
    return struct.pack("<I", 0) + w.tobytes() + b.tobytes()


def write_tiny_ncnn(folder):
    """Записує файли тестової моделі NCNN у структурі, сумісній з експортом Ultralytics."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.ncnn.param").write_text(PARAM, encoding="utf-8")
    (folder / "model.ncnn.bin").write_bytes(tiny_weights())
    (folder / "metadata.yaml").write_text(METADATA, encoding="utf-8")
    return folder
