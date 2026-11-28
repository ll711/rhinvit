import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "datasets/ap10k/ap-10k"


@pytest.fixture(scope="session")
def root():
    return ROOT
