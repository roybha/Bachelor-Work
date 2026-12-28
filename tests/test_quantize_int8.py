"""
Тести скрипта квантування benchmarks/quantize_int8.py.
Справжня модель YOLO не потрібна: використовується мала згорткова модель, створена в самому тесті.
Тести вимагають пакетів onnx та onnxruntime (вони потрібні лише на ПК).
"""

import sys
import cv2
import numpy as np
import pytest
from pathlib import Path
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper
from onboard.detectors.yolo_common import preprocess
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.quantize_int8 import (find_head_exclusions, image_items, load_item,
                                      make_reader, quantize_model, spread, video_items)

SIZE = 32

def make_frames(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8) for _ in range(n)]

def tiny_model(path, names=("conv1", "relu", "conv2"), opset=12):
    """Модель: Conv(3->8) -> Relu -> Conv(8->6). Імена вузлів задаються параметром names."""
    rng = np.random.default_rng(1)
    w1 = numpy_helper.from_array(rng.normal(0, 0.3, (8, 3, 3, 3)).astype(np.float32), "w1")
    b1 = numpy_helper.from_array(rng.normal(0, 0.1, 8).astype(np.float32), "b1")
    w2 = numpy_helper.from_array(rng.normal(0, 0.3, (6, 8, 1, 1)).astype(np.float32), "w2")
    b2 = numpy_helper.from_array(rng.normal(0, 0.1, 6).astype(np.float32), "b2")
    nodes = [
        helper.make_node("Conv", ["images", "w1", "b1"], ["c1"], name=names[0], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"], name=names[1]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["output0"], name=names[2]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, SIZE, SIZE])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, SIZE, SIZE])],
        [w1, b1, w2, b2])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path

def run_model(path, frame):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    blob = preprocess(frame, SIZE)[0]
    return sess.run(None, {sess.get_inputs()[0].name: blob})[0]

# вибір елементів
def test_spread_is_even_and_limited():
    assert spread(list(range(10)), 5) == [0, 2, 4, 6, 9]
    assert spread([1, 2, 3], 10) == [1, 2, 3]
    assert spread([1, 2, 3], 0) == [1, 2, 3]

def test_image_items_filters_files_and_limits(tmp_path):
    for i in range(6):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
    (tmp_path / "notes.txt").write_text("x")
    assert len(image_items(tmp_path, 100)) == 6
    assert len(image_items(tmp_path, 3)) == 3

def test_image_items_empty_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        image_items(tmp_path, 10)

def test_load_item_reads_image_from_cyrillic_path(tmp_path):
    folder = tmp_path / "калібрування"
    folder.mkdir()
    frame = make_frames(1)[0]
    ok, buf = cv2.imencode(".png", frame)
    (folder / "кадр.png").write_bytes(buf.tobytes())
    loaded = load_item(folder / "кадр.png")
    assert np.array_equal(loaded, frame)

def test_load_item_passes_array_through():
    frame = make_frames(1)[0]
    assert load_item(frame) is frame

def test_video_items_and_load(tmp_path):
    path = tmp_path / "v.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (SIZE, SIZE))
    for f in make_frames(20):
        out.write(f)
    out.release()
    items = video_items(path, 5)
    assert len(items) == 5
    assert load_item(items[2]).shape == (SIZE, SIZE, 3)

#  читач калібрувальних даних
def test_reader_yields_blobs_then_none_and_rewinds():
    reader = make_reader(make_frames(3), "images", SIZE)
    got = []
    while (item := reader.get_next()) is not None:
        got.append(item)
    assert len(got) == 3
    assert got[0]["images"].shape == (1, 3, SIZE, SIZE)
    assert got[0]["images"].dtype == np.float32
    reader.rewind()
    assert reader.get_next() is not None


#  вибір вузлів голови
def test_find_head_exclusions_keeps_inner_branch_blocks():
    names = [
        "/model.0/conv/Conv",                                  # основа мережі
        "/model.9/m/Conv",
        "/model.10/cv2.0/cv2.0.0/conv/Conv",                   # інша частина шару 10, не голова
        "/model.10/cv2.0/cv2.0.0/act/Mul",
        "/model.10/cv3.1/cv3.1.1/cv3.1.1.0/conv/Conv",         # вкладений блок гілки класів
        "/model.10/cv3.1/cv3.1.2/Conv",                        # остання згортка гілки
        "/model.10/Concat",
        "/model.10/dfl/conv/Conv",
        "/model.10/Sigmoid",
    ]
    nodes = [helper.make_node("Identity", ["a"], ["b"], name=n) for n in names]
    model = helper.make_model(helper.make_graph(nodes, "g", [], []))
    excluded = set(find_head_exclusions(model))
    assert "/model.0/conv/Conv" not in excluded
    assert "/model.9/m/Conv" not in excluded
    assert "/model.10/cv2.0/cv2.0.0/conv/Conv" not in excluded
    assert "/model.10/cv2.0/cv2.0.0/act/Mul" not in excluded
    assert "/model.10/cv3.1/cv3.1.1/cv3.1.1.0/conv/Conv" not in excluded
    assert {"/model.10/cv3.1/cv3.1.2/Conv", "/model.10/Concat",
            "/model.10/dfl/conv/Conv", "/model.10/Sigmoid"} <= excluded

def test_find_head_exclusions_whole_head_mode():
    names = ["/model.0/conv/Conv", "/model.10/cv2.0/cv2.0.0/conv/Conv", "/model.10/Concat"]
    nodes = [helper.make_node("Identity", ["a"], ["b"], name=n) for n in names]
    model = helper.make_model(helper.make_graph(nodes, "g", [], []))
    excluded = set(find_head_exclusions(model, quantize_inner=False))
    assert excluded == {"/model.10/cv2.0/cv2.0.0/conv/Conv", "/model.10/Concat"}

def test_find_head_exclusions_returns_empty_without_ultralytics_names():
    nodes = [helper.make_node("Identity", ["a"], ["b"], name="conv1")]
    model = helper.make_model(helper.make_graph(nodes, "g", [], []))
    assert find_head_exclusions(model) == []

#  квантування малої моделі
def test_quantize_tiny_model_gives_close_output(tmp_path):
    src = tiny_model(tmp_path / "tiny.onnx")                   # opset 12, його має підняти скрипт
    dst = tmp_path / "tiny_int8.onnx"
    info = quantize_model(src, dst, make_frames(8), imgsz=SIZE, keep_head_fp32=False)
    assert dst.exists()
    assert info["calibration_items"] == 8

    frame = make_frames(1, seed=5)[0]
    fp32 = run_model(src, frame)
    int8 = run_model(dst, frame)
    assert int8.shape == fp32.shape
    assert not np.array_equal(int8, fp32)                      # квантування справді відбулося
    assert np.abs(int8 - fp32).max() < 0.15 * np.abs(fp32).max()

def test_quantized_model_contains_quantize_nodes(tmp_path):
    src = tiny_model(tmp_path / "tiny.onnx")
    dst = tmp_path / "tiny_int8.onnx"
    quantize_model(src, dst, make_frames(4), imgsz=SIZE, keep_head_fp32=False)
    ops = {n.op_type for n in onnx.load(str(dst)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops

def test_quantize_requires_ultralytics_head_by_default(tmp_path):
    src = tiny_model(tmp_path / "tiny.onnx")
    with pytest.raises(ValueError, match="голову Detect"):
        quantize_model(src, tmp_path / "x.onnx", make_frames(2), imgsz=SIZE)

def test_head_last_conv_stays_float(tmp_path):
    names = ("/model.0/conv/Conv", "/model.0/act/Relu", "/model.1/cv2.0/cv2.0.2/Conv")
    src = tiny_model(tmp_path / "tiny.onnx", names=names)
    dst = tmp_path / "tiny_int8.onnx"
    info = quantize_model(src, dst, make_frames(4), imgsz=SIZE, keep_head_fp32=True)
    assert info["excluded_nodes"] == 1

    model = onnx.load(str(dst))
    produced_by_dq = {o for n in model.graph.node if n.op_type == "DequantizeLinear" for o in n.output}
    float_inits = {i.name for i in model.graph.initializer if i.data_type == TensorProto.FLOAT}
    head = next(n for n in model.graph.node if n.name == "/model.1/cv2.0/cv2.0.2/Conv")
    assert head.input[1] in float_inits and head.input[1] not in produced_by_dq   # ваги в FP32
    backbone = next(n for n in model.graph.node if n.name == "/model.0/conv/Conv")
    assert backbone.input[1] in produced_by_dq                                    # а тут ваги квантовані

def test_unknown_method_and_empty_items_are_rejected(tmp_path):
    src = tiny_model(tmp_path / "tiny.onnx")
    with pytest.raises(ValueError):
        quantize_model(src, tmp_path / "x.onnx", make_frames(2), imgsz=SIZE,
                       keep_head_fp32=False, method="magic")
    with pytest.raises(ValueError):
        quantize_model(src, tmp_path / "x.onnx", [], imgsz=SIZE, keep_head_fp32=False)