import os
from pathlib import Path

import yaml


def parse_config(
        path: str
        ) -> dict:
    assert Path(path).exists(), f"Given YAML config path does not exist: {path}"

    with open(path, 'r') as f:
        config = yaml.safe_load(f)

    return config


def get_tmp_path(
        config: dict
        ) -> str:
    return os.environ.get("TMP_DIR", config["experiment"]["tmp_dir"])
