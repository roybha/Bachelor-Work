"""Тести конфігурації, перевірки параметрів і запуску (з фальшивим детектором, без нейромережі)."""

import csv
import json
import sys
import cv2
import numpy as np
import pytest
from pathlib import Path
from onboard.run_onboard import apply_overrides, check_config, load_config, parse_args, run

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

class FakeDetector:
    def detect(self, frame):
        dets = np.array([[10, 10, 40, 40, 0.9, 1]], dtype=np.float32)
        return dets, {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1}

def make_video(path, n=20):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    for _ in range(n):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

def config_for(tmp_path, **pipeline):
    """Конфігурація за замовчуванням, але з файлами з тимчасової папки."""
    make_video(tmp_path / "in.mp4")
    (tmp_path / "m.onnx").write_bytes(b"x")
    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["model"]["path"] = str(tmp_path / "m.onnx")
    cfg["source"].update(path=str(tmp_path / "in.mp4"), max_frames=None)
    cfg["pipeline"].update(pace=False, **pipeline)
    cfg["output"]["dir"] = str(tmp_path / "out")
    return cfg

def test_default_config_has_all_sections():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    for section in ("model", "source", "pipeline", "tracker", "output", "classes"):
        assert section in cfg
    check_config(cfg, check_files=False)           # значення за замовчуванням коректні

def test_command_line_overrides_config_file():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    args = parse_args(["--mode", "async", "--every", "4", "--no-video", "--no-compensate",
                       "--threads", "3", "--source", "x.mp4"])
    cfg = apply_overrides(cfg, args)
    assert cfg["pipeline"]["mode"] == "async"
    assert cfg["pipeline"]["detect_every_n"] == 4
    assert cfg["pipeline"]["compensate"] is False
    assert cfg["model"]["threads"] == 3
    assert cfg["output"]["video"] is False
    assert cfg["source"]["path"] == "x.mp4"
    assert cfg["output"]["csv"] is True               # не вказано, лишилось з файлу

def test_check_config_accepts_valid_files(tmp_path):
    check_config(config_for(tmp_path, mode="async"))

def test_check_config_reports_all_problems(tmp_path):
    cfg = config_for(tmp_path, mode="turbo", detect_every_n=0)
    cfg["tracker"]["low_thresh"] = 0.9
    cfg["source"]["path"] = str(tmp_path / "немає.mp4")
    with pytest.raises(ValueError) as error:
        check_config(cfg)
    text = str(error.value)
    assert "turbo" in text and "low_thresh" in text and "немає.mp4" in text

def test_check_config_detect_every_n_ignored_in_async(tmp_path):
    check_config(config_for(tmp_path, mode="async", detect_every_n=0))

def test_check_config_enc_needs_key(tmp_path):
    cfg = config_for(tmp_path, mode="sync")
    (tmp_path / "m.onnx.enc").write_bytes(b"x")
    cfg["model"].update(path=str(tmp_path / "m.onnx.enc"), key=str(tmp_path / "no.key"))
    with pytest.raises(ValueError, match="ключ"):
        check_config(cfg)

@pytest.mark.parametrize("mode, extra", [("sync", {}), ("async", {}),
                                         ("async", {"compensate": False})])
def test_run_writes_csv_video_and_summary(tmp_path, mode, extra):
    cfg = config_for(tmp_path, mode=mode, detect_every_n=2, **extra)
    summary, records, files = run(cfg, detector=FakeDetector())

    assert len(records) == 20 and summary["frames"] == 20
    rows = list(csv.DictReader(open(files["csv"], encoding="utf-8")))
    assert len(rows) == 20
    assert Path(files["video"]).stat().st_size > 0
    saved = json.load(open(files["summary"], encoding="utf-8"))
    assert saved["mode"] == mode and saved["frames"] == 20
    if mode == "async":
        assert saved["compensate"] is extra.get("compensate", True)

def test_output_files_are_named_by_mode(tmp_path):
    _, _, files = run(config_for(tmp_path, mode="sync", detect_every_n=4), detector=FakeDetector())
    assert Path(files["csv"]).name == "in_sync_n4.csv"
    _, _, files = run(config_for(tmp_path, mode="async", compensate=False), detector=FakeDetector())
    assert Path(files["csv"]).name == "in_async_nocomp.csv"

def test_zero_values_from_command_line_are_not_ignored(tmp_path):
    cfg = config_for(tmp_path, mode="sync", detect_every_n=2)
    cfg = apply_overrides(cfg, parse_args(["--every", "0"]))
    assert cfg["pipeline"]["detect_every_n"] == 0
    with pytest.raises(ValueError, match="detect_every_n"):
        check_config(cfg)
