from fastapi.testclient import TestClient


def _post(client: TestClient, content: bytes, risk_level: str = "0.15", max_weight: str = "0.15"):
    return client.post(
        "/optimize-portfolio",
        files={"file": ("returns.csv", content, "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )


def test_returns_portfolio_with_the_expected_shape(client: TestClient, sample_csv_bytes: bytes) -> None:
    response = _post(client, sample_csv_bytes)
    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert len(portfolio) == 12
    assert abs(sum(portfolio.values()) - 1) < 1e-4
    assert all(0 <= w <= 0.15 + 1e-6 for w in portfolio.values())
    assert response.headers["content-type"] == "application/json"


def test_example_from_the_statement(client: TestClient, sample_csv_bytes: bytes) -> None:
    response = _post(client, sample_csv_bytes, risk_level="1.0", max_weight="0.15")
    assert response.status_code == 200


def test_infeasible_risk_returns_422(client: TestClient, sample_csv_bytes: bytes) -> None:
    response = _post(client, sample_csv_bytes, risk_level="0.0001")
    assert response.status_code == 422
    assert "lowest volatility" in response.json()["detail"]


def test_max_weight_too_low_returns_422(client: TestClient, sample_csv_bytes: bytes) -> None:
    response = _post(client, sample_csv_bytes, max_weight="0.05")
    assert response.status_code == 422


def test_invalid_form_values_return_422(client: TestClient, sample_csv_bytes: bytes) -> None:
    assert _post(client, sample_csv_bytes, risk_level="-1").status_code == 422
    assert _post(client, sample_csv_bytes, max_weight="2").status_code == 422
    assert _post(client, sample_csv_bytes, risk_level="abc").status_code == 422


def test_bad_csv_returns_400(client: TestClient) -> None:
    response = _post(client, b",A,B\n2024-01-01,0.01,hello\n")
    assert response.status_code == 400


def test_missing_file_returns_422(client: TestClient) -> None:
    response = client.post("/optimize-portfolio", data={"risk_level": "0.1", "max_weight": "0.2"})
    assert response.status_code == 422


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_file_too_large_returns_413(client: TestClient) -> None:
    from app.api.dependencies import get_settings
    from app.config import Settings

    client.app.dependency_overrides[get_settings] = lambda: Settings(max_upload_bytes=10)
    try:
        assert _post(client, b",A\n2024-01-01,0.01\n" * 5).status_code == 413
    finally:
        client.app.dependency_overrides.clear()


def test_root_redirects_to_docs(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (307, 308)
    assert response.headers["location"] == "/docs"
