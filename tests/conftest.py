from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample_returns.csv"


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def sample_csv_bytes() -> bytes:
    return SAMPLE_CSV.read_bytes()


def make_csv(returns: np.ndarray, tickers: list[str], with_dates: bool = True) -> bytes:
    lines = [",".join(([""] if with_dates else []) + tickers)]
    for i, row in enumerate(returns):
        prefix = [f"2024-01-{(i % 28) + 1:02d}"] if with_dates else []
        lines.append(",".join(prefix + [f"{v:.8f}" for v in row]))
    return "\n".join(lines).encode()
