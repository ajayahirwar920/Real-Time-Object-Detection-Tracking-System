from src.settings import Settings, load_config
from src.utils import FPSMeter, read_bytes


def test_missing_config_uses_defaults():
    assert load_config("does_not_exist.yaml")["model"]["onnx_threads"] == 2


def test_config_overrides_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  onnx_threads: 1\n")
    cfg = load_config(str(p))
    assert cfg["model"]["onnx_threads"] == 1 and cfg["camera"]["width"] == 640


def test_invalid_yaml_falls_back(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: [unclosed")
    assert load_config(str(p))["model"]["path"].endswith(".onnx")


def test_settings_lists_are_not_shared():
    a, b = Settings(), Settings()
    a.classes.append(1)
    assert b.classes == []


def test_read_bytes_missing_file():
    assert read_bytes("nope.csv") == b"" and read_bytes(None) == b""


def test_fps_meter_returns_a_number():
    m = FPSMeter()
    assert m.tick() == 0.0
    assert isinstance(m.tick(), float)