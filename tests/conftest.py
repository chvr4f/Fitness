from __future__ import annotations

import pytest

from formguard.config import FormGuardConfig, load_config


@pytest.fixture(scope="session")
def cfg() -> FormGuardConfig:
    """The project's real default config (tests use the same thresholds as the demo)."""
    return load_config()
