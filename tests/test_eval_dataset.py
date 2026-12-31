"""Тести читання датасету YOLO (benchmarks/eval_dataset.py)."""

import sys
import cv2
import numpy as np
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.eval_dataset import (iter_samples, label_path, list_images,
                                     load_data_yaml, read_image, read_labels)

def save_image(path, width=200, height=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", np.full((height, width, 3), 90, dtype=np.uint8))
    buf.tofile(str(path))

def make_dataset(tmp_path, split_line="val: images/val"):
    """Датасет із двох зображень: перше з двома об'єктами, друге без файлу розмітки."""
    save_image(tmp_path / "images/val/a.jpg")
    save_image(tmp_path / "images/val/b.jpg")
    (tmp_path / "labels/val").mkdir(parents=True)
    (tmp_path / "labels/val/a.txt").write_text(
        "0 0.5 0.5 0.5 0.5\n\n3 0.25 0.5 0.1 0.2\n", encoding="utf-8")
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(f"path: .\n{split_line}\nnames:\n  0: Artillery\n  1: Helicopter\n"
                         f"  2: Tank\n  3: Truck\n", encoding="utf-8")
    return yaml_path

def test_label_path_replaces_last_images_folder():
    assert label_path(Path("d/images/val/a.jpg")) == Path("d/labels/val/a.txt")
    assert label_path(Path("images/images/x.png")) == Path("images/labels/x.txt")

def test_data_yaml_names_and_root(tmp_path):
    data = load_data_yaml(make_dataset(tmp_path))
    assert data["names"] == ["Artillery", "Helicopter", "Tank", "Truck"]
    assert data["root"] == tmp_path.resolve()

def test_names_can_be_a_list(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text("val: v\nnames: [a, b]\n", encoding="utf-8")
    assert load_data_yaml(p)["names"] == ["a", "b"]

def test_missing_yaml_or_names_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data_yaml(tmp_path / "nope.yaml")
    p = tmp_path / "d.yaml"
    p.write_text("val: v\n", encoding="utf-8")
    with pytest.raises(ValueError, match="names"):
        load_data_yaml(p)

def test_list_images_from_folder_is_sorted(tmp_path):
    data = load_data_yaml(make_dataset(tmp_path))
    assert [p.name for p in list_images(data, "val")] == ["a.jpg", "b.jpg"]

def test_list_images_from_txt_file(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "val.txt").write_text("./images/val/b.jpg\n\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text("path: .\nval: val.txt\nnames: [a]\n", encoding="utf-8")
    images = list_images(load_data_yaml(tmp_path / "data.yaml"), "val")
    assert [p.name for p in images] == ["b.jpg"]

def test_unknown_split_and_empty_split_are_reported(tmp_path):
    data = load_data_yaml(make_dataset(tmp_path))
    with pytest.raises(ValueError, match="test"):
        list_images(data, "test")
    (tmp_path / "empty").mkdir()
    data["cfg"]["val"] = "empty"
    with pytest.raises(ValueError, match="немає зображень"):
        list_images(data, "val")

def test_read_labels_converts_to_pixels(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("0 0.5 0.5 0.5 0.5\n3 0.25 0.5 0.1 0.2\n", encoding="utf-8")
    labels = read_labels(f, 200, 100)
    assert labels.shape == (2, 5)
    assert np.allclose(labels[0], [0, 50, 25, 150, 75])
    assert np.allclose(labels[1], [3, 40, 40, 60, 60])

def test_missing_label_file_means_no_objects(tmp_path):
    assert read_labels(tmp_path / "none.txt", 200, 100).shape == (0, 5)

def test_polygon_label_becomes_bounding_box(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text("2 0.1 0.2 0.5 0.2 0.3 0.8\n", encoding="utf-8")
    labels = read_labels(f, 100, 100)
    assert np.allclose(labels[0], [2, 10, 20, 50, 80])

def test_bad_label_lines_are_reported_with_position(tmp_path):
    f = tmp_path / "b.txt"
    f.write_text("0 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="рядок 1"):
        read_labels(f, 10, 10)
    f.write_text("0 0.5 0.5 0.5 0.5\n9 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="клас 9"):
        read_labels(f, 10, 10, num_classes=4)
    f.write_text("a b c d e\n", encoding="utf-8")
    with pytest.raises(ValueError, match="числа"):
        read_labels(f, 10, 10)

def test_iter_samples_reads_image_and_labels(tmp_path):
    data = load_data_yaml(make_dataset(tmp_path))
    samples = list(iter_samples(list_images(data, "val"), len(data["names"])))
    assert [s[0].name for s in samples] == ["a.jpg", "b.jpg"]
    assert samples[0][1].shape == (100, 200, 3)
    assert samples[0][2].shape == (2, 5) and samples[1][2].shape == (0, 5)

def test_read_image_works_with_cyrillic_path(tmp_path):
    p = tmp_path / "папка" / "знімок.jpg"
    save_image(p)
    assert read_image(p).shape == (100, 200, 3)

def test_unreadable_image_is_reported(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="прочитати"):
        read_image(bad)
