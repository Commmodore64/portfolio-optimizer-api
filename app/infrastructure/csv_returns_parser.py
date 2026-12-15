"""Parse the returns CSV into a ReturnsMatrix.

Expected layout (same as Fintual's sample file):

    ,SPY US Equity,QQQM US Equity,...
    2023-05-15,,,...                  <- first row may be empty
    2023-05-16,-0.0066,0.0009,...

The first column is the date when its header is empty or looks like a date label;
otherwise every column is treated as a ticker. Rows with any missing value are
dropped, so all assets are measured on the same dates.
"""

from __future__ import annotations

import csv
import io

import numpy as np

from app.domain.exceptions import InvalidReturnsDataError
from app.domain.models import ReturnsMatrix

_DATE_HEADERS = {"", "date", "dates", "fecha", "fechas", "index", "unnamed: 0"}


class CsvReturnsParser:
    """Adapter that implements the service's ReturnsParser port for CSV files."""

    def __init__(self, *, min_observations: int, max_assets: int) -> None:
        self._min_observations = min_observations
        self._max_assets = max_assets

    def parse(self, content: bytes) -> ReturnsMatrix:
        return parse_returns_csv(content, min_observations=self._min_observations, max_assets=self._max_assets)


def parse_returns_csv(content: bytes, *, min_observations: int, max_assets: int) -> ReturnsMatrix:
    text = _decode(content)
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise InvalidReturnsDataError("The CSV needs a header row with tickers and at least one data row.")

    header = [cell.strip() for cell in rows[0]]
    has_date_column = header[0].lower() in _DATE_HEADERS
    tickers = header[1:] if has_date_column else header
    if not tickers or any(not ticker for ticker in tickers):
        raise InvalidReturnsDataError("Every column needs a ticker in the header row.")
    if len(tickers) > max_assets:
        raise InvalidReturnsDataError(f"Too many assets ({len(tickers)}); the limit is {max_assets}.")

    data = [_parse_row(row, has_date_column, len(tickers), line) for line, row in enumerate(rows[1:], start=2)]
    matrix = np.array(data, dtype=np.float64)
    complete = matrix[~np.isnan(matrix).any(axis=1)]

    if complete.shape[0] < min_observations:
        raise InvalidReturnsDataError(
            f"Only {complete.shape[0]} dates have returns for every asset; at least {min_observations} are needed."
        )
    return ReturnsMatrix(tickers=tuple(tickers), values=complete)


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidReturnsDataError("The file must be a UTF-8 encoded CSV.") from exc


def _parse_row(row: list[str], has_date_column: bool, n_tickers: int, line: int) -> list[float]:
    cells = row[1:] if has_date_column else row
    cells = cells + [""] * (n_tickers - len(cells))
    if len(cells) > n_tickers:
        raise InvalidReturnsDataError(f"Line {line} has more values than tickers in the header.")
    return [_parse_cell(cell, line) for cell in cells]


def _parse_cell(cell: str, line: int) -> float:
    value = cell.strip()
    if value == "" or value.lower() in {"nan", "na", "null"}:
        return float("nan")
    try:
        number = float(value)
    except ValueError as exc:
        raise InvalidReturnsDataError(f"Line {line}: '{value}' is not a number.") from exc
    if not np.isfinite(number):
        raise InvalidReturnsDataError(f"Line {line}: '{value}' is not a finite number.")
    return number
