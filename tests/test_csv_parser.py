import numpy as np
import pytest

from app.domain.exceptions import InvalidReturnsDataError
from app.infrastructure.csv_returns_parser import parse_returns_csv
from tests.conftest import make_csv


def test_parses_sample_layout_with_date_column_and_empty_first_row(sample_csv_bytes: bytes) -> None:
    matrix = parse_returns_csv(sample_csv_bytes, min_observations=30, max_assets=500)
    assert matrix.n_assets == 12
    assert matrix.tickers[0] == "SPY US Equity"
    assert matrix.n_observations == 650  # the empty first row is dropped


def test_accepts_csv_without_date_column() -> None:
    data = np.random.default_rng(0).normal(0, 0.01, (40, 3))
    matrix = parse_returns_csv(make_csv(data, ["A", "B", "C"], with_dates=False), min_observations=30, max_assets=10)
    assert matrix.tickers == ("A", "B", "C")
    np.testing.assert_allclose(matrix.values, data, atol=1e-8)


def test_rejects_non_numeric_values() -> None:
    content = b",A,B\n2024-01-01,0.01,abc\n"
    with pytest.raises(InvalidReturnsDataError, match="not a number"):
        parse_returns_csv(content, min_observations=1, max_assets=10)


def test_rejects_too_few_complete_rows() -> None:
    data = np.random.default_rng(0).normal(0, 0.01, (10, 2))
    with pytest.raises(InvalidReturnsDataError, match="at least 30"):
        parse_returns_csv(make_csv(data, ["A", "B"]), min_observations=30, max_assets=10)


def test_rejects_duplicate_tickers() -> None:
    data = np.random.default_rng(0).normal(0, 0.01, (40, 2))
    with pytest.raises(InvalidReturnsDataError, match="unique"):
        parse_returns_csv(make_csv(data, ["A", "A"]), min_observations=30, max_assets=10)


def test_rejects_empty_file() -> None:
    with pytest.raises(InvalidReturnsDataError):
        parse_returns_csv(b"", min_observations=1, max_assets=10)


def test_drops_dates_where_any_asset_is_missing() -> None:
    lines = [",A,B"] + [f"2024-01-{i:02d},0.01,{'' if i == 3 else '0.02'}" for i in range(1, 6)]
    matrix = parse_returns_csv("\n".join(lines).encode(), min_observations=1, max_assets=10)
    assert matrix.n_observations == 4


def test_rejects_prices_instead_of_returns() -> None:
    prices = 100 + np.random.default_rng(0).normal(0, 1, (40, 2))
    with pytest.raises(InvalidReturnsDataError, match="prices"):
        parse_returns_csv(make_csv(prices, ["A", "B"]), min_observations=30, max_assets=10)


def test_rejects_return_below_minus_one() -> None:
    data = np.full((40, 2), 0.01)
    data[5, 0] = -1.5
    with pytest.raises(InvalidReturnsDataError, match="-100"):
        parse_returns_csv(make_csv(data, ["A", "B"]), min_observations=30, max_assets=10)


def test_rejects_too_many_assets() -> None:
    data = np.random.default_rng(0).normal(0, 0.01, (40, 3))
    with pytest.raises(InvalidReturnsDataError, match="Too many assets"):
        parse_returns_csv(make_csv(data, ["A", "B", "C"]), min_observations=30, max_assets=2)


def test_rejects_non_utf8_file() -> None:
    with pytest.raises(InvalidReturnsDataError, match="UTF-8"):
        parse_returns_csv(b"\xff\xfe\x00bad", min_observations=1, max_assets=10)
