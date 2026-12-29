"""
Тести завантаження і шифрування моделі (onboard/security/model_loader.py).
Перевіряють, що зашифрований файл повертає вихідні байти, а неправильний ключ відхиляється.
"""

import sys
from pathlib import Path
import pytest
from cryptography.fernet import Fernet, InvalidToken
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from onboard.security.model_loader import encrypt_file, load_model_bytes, load_ncnn_model

SECRET = b"MODEL-WEIGHTS-" + bytes(range(256)) * 10

def make_key(path):
    path.write_bytes(Fernet.generate_key())
    return path

def test_plain_file_is_returned_as_is(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    assert load_model_bytes(f) == SECRET

def test_encrypt_then_load_gives_original_bytes(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    enc = encrypt_file(f, key)
    assert enc.name == "m.onnx.enc"
    assert load_model_bytes(enc, key) == SECRET

def test_encrypted_file_does_not_contain_plain_data(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    enc = encrypt_file(f, key)
    assert b"MODEL-WEIGHTS-" not in enc.read_bytes()

def test_source_file_is_kept(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    encrypt_file(f, key)
    assert f.read_bytes() == SECRET

def test_wrong_key_is_rejected(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    other = make_key(tmp_path / "other.key")
    enc = encrypt_file(f, key)
    with pytest.raises(InvalidToken):
        load_model_bytes(enc, other)

def test_key_file_with_trailing_newline_works(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    key.write_bytes(Fernet.generate_key() + b"\n")
    enc = encrypt_file(f, key)
    assert load_model_bytes(enc, key) == SECRET

def test_loading_writes_nothing_to_disk(tmp_path):
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    key = make_key(tmp_path / "secret.key")
    enc = encrypt_file(f, key)
    before = sorted(p.name for p in tmp_path.iterdir())
    load_model_bytes(enc, key)
    assert sorted(p.name for p in tmp_path.iterdir()) == before

# модель NCNN
def make_ncnn_dir(folder, with_meta=True):
    folder.mkdir()
    (folder / "model.ncnn.param").write_bytes(b"7767517\n")
    (folder / "model.ncnn.bin").write_bytes(SECRET)
    if with_meta:
        (folder / "metadata.yaml").write_text("names:\n  0: a\n  1: b\nimgsz:\n- 640\n- 640\n",
                                              encoding="utf-8")
    return folder

def test_load_ncnn_model_returns_param_weights_and_meta(tmp_path):
    folder = make_ncnn_dir(tmp_path / "m_ncnn_model")
    param, weights, meta = load_ncnn_model(folder)
    assert param == "7767517\n"
    assert weights == SECRET
    assert meta["names"] == {0: "a", 1: "b"}
    assert meta["imgsz"] == [640, 640]

def test_load_ncnn_model_without_metadata_gives_empty_dict(tmp_path):
    folder = make_ncnn_dir(tmp_path / "m_ncnn_model", with_meta=False)
    assert load_ncnn_model(folder)[2] == {}

def test_load_ncnn_model_missing_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_ncnn_model(tmp_path)

#  шифрування моделі NCNN
def test_encrypt_ncnn_dir_roundtrip(tmp_path):
    from onboard.security.model_loader import encrypt_ncnn_dir, load_ncnn_model
    src = make_ncnn_dir(tmp_path / "m_ncnn_model")
    key = make_key(tmp_path / "secret.key")
    dst = encrypt_ncnn_dir(src, key)
    assert dst.name == "m_ncnn_model_enc"
    assert sorted(p.name for p in dst.iterdir()) == [
        "metadata.yaml", "model.ncnn.bin.enc", "model.ncnn.param.enc"]
    assert load_ncnn_model(dst, key) == load_ncnn_model(src)

def test_encrypted_ncnn_files_contain_no_plain_data(tmp_path):
    from onboard.security.model_loader import encrypt_ncnn_dir
    src = make_ncnn_dir(tmp_path / "m_ncnn_model")
    dst = encrypt_ncnn_dir(src, make_key(tmp_path / "secret.key"))
    assert b"MODEL-WEIGHTS-" not in (dst / "model.ncnn.bin.enc").read_bytes()
    assert b"7767517" not in (dst / "model.ncnn.param.enc").read_bytes()

def test_encrypted_ncnn_needs_key_and_rejects_wrong_key(tmp_path):
    from onboard.security.model_loader import encrypt_ncnn_dir, load_ncnn_model
    src = make_ncnn_dir(tmp_path / "m_ncnn_model")
    dst = encrypt_ncnn_dir(src, make_key(tmp_path / "secret.key"))
    with pytest.raises(ValueError, match="ключ"):
        load_ncnn_model(dst)
    with pytest.raises(InvalidToken):
        load_ncnn_model(dst, make_key(tmp_path / "other.key"))

def test_plain_ncnn_files_win_over_encrypted_ones(tmp_path):
    from onboard.security.model_loader import encrypt_ncnn_dir, load_ncnn_model
    src = make_ncnn_dir(tmp_path / "m_ncnn_model")
    key = make_key(tmp_path / "secret.key")
    encrypt_ncnn_dir(src, key, out_dir=src)                # .enc-файли поруч зі звичайними
    (src / "model.ncnn.bin").write_bytes(b"other")
    assert load_ncnn_model(src, key)[1] == b"other"

def test_encrypt_ncnn_dir_keeps_source_unchanged(tmp_path):
    from onboard.security.model_loader import encrypt_ncnn_dir
    src = make_ncnn_dir(tmp_path / "m_ncnn_model")
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    encrypt_ncnn_dir(src, make_key(tmp_path / "secret.key"))
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before

def test_encrypt_model_cli_handles_file_and_folder(tmp_path):
    from benchmarks.encrypt_model import main
    key = make_key(tmp_path / "secret.key")
    f = tmp_path / "m.onnx"
    f.write_bytes(SECRET)
    assert main([str(f), str(key)]).name == "m.onnx.enc"
    folder = make_ncnn_dir(tmp_path / "x_ncnn_model")
    assert main([str(folder), str(key)]).name == "x_ncnn_model_enc"
