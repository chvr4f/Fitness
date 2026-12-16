from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from formguard.config import DEFAULT_CONFIG_PATH, ConfigError, FormGuardConfig, load_config


def _raw() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_default_config_loads(cfg: FormGuardConfig) -> None:
    assert cfg.rules.depth.views == ("side", "front")
    assert isinstance(cfg.rules.forward_lean.max_trunk_deg, float)
    assert cfg.scoring.weights.for_label("heel_lift") > 0


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    data = _raw()
    data["rules"]["depth"]["max_hip_rell"] = 0.1  # typo
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(_write(tmp_path, data))


def test_missing_key_is_rejected(tmp_path: Path) -> None:
    data = _raw()
    del data["reps"]["enter_descent"]
    with pytest.raises(ConfigError, match="missing key"):
        load_config(_write(tmp_path, data))


def test_inconsistent_thresholds_are_rejected(tmp_path: Path) -> None:
    data = _raw()
    data["reps"]["stand_return"] = 0.5  # above enter_descent
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, data))


def test_bad_view_name_is_rejected(tmp_path: Path) -> None:
    data = _raw()
    data["rules"]["knee_valgus"]["views"] = ["top"]
    with pytest.raises(ConfigError, match="unknown view"):
        load_config(_write(tmp_path, data))
