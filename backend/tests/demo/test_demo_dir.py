"""`demo_dir()`: dónde se generan las bases de las demos según el entorno."""

from pathlib import Path

import pytest

from app.demo import catalog


def test_la_variable_de_entorno_manda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ASKYOURDATA_DATA_DIR", str(tmp_path / "datos"))
    assert catalog.demo_dir() == tmp_path / "datos" / "demo"


def test_usa_el_volumen_de_la_imagen_si_existe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ASKYOURDATA_DATA_DIR", raising=False)
    volumen = tmp_path / "data"
    volumen.mkdir()
    monkeypatch.setattr(catalog, "DEFAULT_DATA_DIR", volumen)
    assert catalog.demo_dir() == volumen / "demo"


def test_fuera_de_la_imagen_cae_en_data_local(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Sin `/data` (desarrollo con `uv run uvicorn`) la demo no debe fallar con un 500."""
    monkeypatch.delenv("ASKYOURDATA_DATA_DIR", raising=False)
    monkeypatch.setattr(catalog, "DEFAULT_DATA_DIR", tmp_path / "no-existe")
    assert catalog.demo_dir() == Path("data") / "demo"
