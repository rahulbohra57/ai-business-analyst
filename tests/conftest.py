import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.data_loader import load_dataset  # noqa: E402


@pytest.fixture
def sales():
    return load_dataset((ROOT / "sample_data/sales_data.csv").read_bytes(), "sales_data.csv")[0]
