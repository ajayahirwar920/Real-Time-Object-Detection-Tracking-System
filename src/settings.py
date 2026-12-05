from dataclasses import dataclass, field

import yaml

DEFAULTS = {
    "model": {"path": "models/yolov8n.onnx", "onnx_threads": 2},
    "camera": {"width": 640, "height": 480},
    "tracking": {"conf": 0.45, "max_age": 60},
    "processing": {"detect_every": 1},
}


def load_config(path = "config.yaml"):
    "DEFAULTS first, then override with whatever config.yaml provides."
    cfg = {k: dict(v) for k, v in DEFAULTS.items()}
    try:
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for section, values in user.items():
            if isinstance(values, dict) and section in cfg:
                cfg[section].update(values)
    except FileNotFoundError:
        pass
    except yaml.YAMLError as e:
        print(f"[confi] Invalid YAML, using defaults:{e}")
        
    return cfg


@dataclass
class Settings:
    """Everything the sidebar controls. passed to the pipeline on evry frame."""
    conf: float = 0.45
    classes: list = field(default_factory=list)
    detect_every: int = 1
    max_age: int = 60
    show_boxes: bool = True
    show_labels: bool = True
    show_conf: bool = True
    show_trails: bool = True
    line_on: bool = False
    line_pos: int = 50
    line_flip: bool = False
    roi_on: bool = False
    roi_x: tuple = (15, 85)
    roi_y: tuple = (12, 90)
    log_csv: bool = True
    