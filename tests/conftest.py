from pathlib import Path

import pytest

EXEMPLES = Path(__file__).parent / "exemples"


@pytest.fixture
def exemples() -> Path:
    return EXEMPLES