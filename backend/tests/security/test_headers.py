"""Toda respuesta lleva las cabeceras de seguridad, venga de la API, la interfaz o el widget."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import API_PREFIX, create_app
from app.security.headers import SECURITY_HEADERS


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    (tmp_path / "index.html").write_text("<!doctype html>")
    widget = tmp_path / "embed" / "v1"
    widget.mkdir(parents=True)
    (widget / "askyourdata.js").write_text("export {};")
    return TestClient(create_app(static_dir=tmp_path))


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/", 200),
        ("/chat", 200),
        ("/embed/v1/askyourdata.js", 200),
        (f"{API_PREFIX}/health", 200),
        (f"{API_PREFIX}/auth/me", 401),
        (f"{API_PREFIX}/no-existe", 404),
    ],
)
def test_cabeceras_en_toda_respuesta(client: TestClient, path: str, status: int) -> None:
    response = client.get(path)

    assert response.status_code == status
    for name, value in SECURITY_HEADERS.items():
        assert response.headers.get_list(name) == [value]


def test_el_widget_se_sirve_como_javascript(client: TestClient) -> None:
    # Con `nosniff` el navegador se niega a ejecutar un script con otro tipo.
    response = client.get("/embed/v1/askyourdata.js")

    assert "javascript" in response.headers["content-type"]
