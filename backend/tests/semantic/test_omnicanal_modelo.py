"""El modelo semántico de «Comercio omnicanal» contra el esquema real que genera la semilla."""

import importlib
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.demo.omnicanal_esquema import TABLAS
from app.demo.omnicanal_seed import generar
from app.semantic.context import Privacy, build_context
from app.semantic.schema import SemanticModel, parse_semantic_model

EJEMPLO = Path(__file__).parents[3] / "examples" / "omnicanal" / "semantic-model.yaml"
HASTA = date(2026, 12, 1)


def _crudo() -> dict[str, Any]:
    yaml = importlib.import_module("yaml")
    data: dict[str, Any] = yaml.safe_load(EJEMPLO.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def modelo() -> SemanticModel:
    return parse_semantic_model(_crudo())


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> sqlite3.Connection:
    ruta = tmp_path_factory.mktemp("omni_modelo") / "omnicanal.db"
    generar(ruta, seed=42, hasta=HASTA, facturas=3_000)
    return sqlite3.connect(ruta)


def _tipo(texto: str) -> str:
    """`VARCHAR(12)` y `varchar(12)` son el mismo tipo."""
    return re.sub(r"\s+", "", texto).lower()


def test_cubre_las_18_tablas_y_la_vista_sin_sobrar_ninguna(modelo: SemanticModel) -> None:
    assert {t.name for t in modelo.tables} == {*TABLAS, "catalogo"}
    assert len(modelo.tables) == 19


def test_cada_tabla_y_columna_existe_con_su_tipo(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    for tabla in modelo.tables:
        filas = db.execute(f"PRAGMA table_info({tabla.name})").fetchall()
        reales = {f[1]: f for f in filas}
        assert set(reales) == {c.name for c in tabla.columns}, tabla.name
        for col in tabla.columns:
            assert _tipo(col.type or "") == _tipo(reales[col.name][2]), f"{tabla.name}.{col.name}"
        pk_real = [f[1] for f in sorted(filas, key=lambda f: f[5]) if f[5]]
        assert tabla.primary_key == pk_real, tabla.name


def test_las_llaves_foraneas_son_exactamente_las_relaciones(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    fks = set()
    for tabla in TABLAS:
        for f in db.execute(f"PRAGMA foreign_key_list({tabla})"):
            fks.add((f"{tabla}.{f[3]}", f"{f[2]}.{f[4]}"))
    # Una vista no tiene llaves foráneas: su relación solo existe en el modelo.
    fks.add(("productos.categoria_id", "catalogo.categoria_id"))
    relaciones = {(r.from_, r.to) for r in modelo.relationships}
    assert relaciones == fks
    assert len(relaciones) == len(modelo.relationships)


def test_toda_tabla_tiene_descripcion_y_sinonimos(modelo: SemanticModel) -> None:
    for tabla in modelo.tables:
        assert tabla.description, tabla.name
        assert tabla.synonyms, tabla.name


def test_toda_columna_no_id_tiene_rol_y_las_medidas_son_numericas(modelo: SemanticModel) -> None:
    for tabla in modelo.tables:
        for col in tabla.columns:
            assert col.role != "other" or col.hidden, f"{tabla.name}.{col.name}"
            if col.role == "measure":
                assert _tipo(col.type or "") == "integer", f"{tabla.name}.{col.name}"
            if col.role == "time":
                assert _tipo(col.type or "") == "date", f"{tabla.name}.{col.name}"
            if col.name.endswith("_id"):
                assert col.role == "id", f"{tabla.name}.{col.name}"


def test_hay_los_cuatro_roles_de_columna(modelo: SemanticModel) -> None:
    usados = {c.role for t in modelo.tables for c in t.columns}
    assert {"id", "dimension", "measure", "time"} <= usados


def test_datos_personales_ocultos(modelo: SemanticModel) -> None:
    clientes = next(t for t in modelo.tables if t.name == "clientes")
    ocultas = {c.name for c in clientes.columns if c.hidden}
    assert ocultas == {"documento", "email"}


def test_los_valores_de_muestra_existen_en_los_datos(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    for tabla in modelo.tables:
        for col in tabla.columns:
            if not col.sample_values:
                continue
            reales = {r[0] for r in db.execute(f"SELECT DISTINCT {col.name} FROM {tabla.name}")}
            for valor in col.sample_values:
                assert valor in reales, f"{tabla.name}.{col.name}: {valor!r}"


def test_las_descripciones_no_repiten_valores_de_muestra(modelo: SemanticModel) -> None:
    """Los valores de muestra solo salen con privacidad `samples`: no pueden filtrarse por texto."""
    muestras = {
        str(v) for t in modelo.tables for c in t.columns for v in c.sample_values if len(str(v)) > 3
    }
    # `business_context` va siempre en el prompt y explica los estados (PAGADA…): queda fuera.
    textos: list[str] = []
    for tabla in modelo.tables:
        textos += [tabla.description or "", *tabla.synonyms]
        for col in tabla.columns:
            textos += [col.description or "", *col.synonyms]
    for metrica in modelo.metrics:
        textos += [metrica.description or "", metrica.label, *metrica.synonyms]
    for rol in modelo.security.roles:
        textos.append(rol.description or "")
    palabras = {p for texto in textos for p in re.findall(r"[\wáéíóúñÁÉÍÓÚÑ]+", texto)}
    frases = " | ".join(textos)
    repetidas = {m for m in muestras if m in palabras or (" " in m and m in frases)}
    assert not repetidas, f"Valores de muestra repetidos en descripciones: {sorted(repetidas)}"


@pytest.mark.parametrize("privacidad", ["schema", "aggregates"])
def test_el_contexto_sin_samples_no_trae_valores_de_muestra(
    modelo: SemanticModel, privacidad: Privacy
) -> None:
    con = build_context(modelo, privacy="samples")
    sin = build_context(modelo, privacy=privacidad)
    assert "sample" not in sin.lower()
    assert "MAYORISTA" in con
    for palabra in ("MAYORISTA", "FECHA_ESPECIAL", "Black Friday 2025", "Producto defectuoso"):
        assert palabra not in sin


@pytest.mark.parametrize("privacidad", ["schema", "aggregates", "samples"])
def test_el_contexto_nunca_trae_columnas_ocultas(
    modelo: SemanticModel, privacidad: Privacy
) -> None:
    texto = build_context(modelo, privacy=privacidad)
    assert "- documento" not in texto
    assert "- email" not in texto
    assert "Cédula o NIT" not in texto


def test_el_contexto_por_rol_oculta_tablas(modelo: SemanticModel) -> None:
    texto = build_context(modelo, role="analista_logistica")
    assert "### inventario" in texto
    assert "### clientes" not in texto
    assert "### facturas" not in texto


def test_las_metricas_cubren_el_catalogo_pedido(modelo: SemanticModel) -> None:
    nombres = {m.name for m in modelo.metrics}
    assert {
        "ventas_netas",
        "margen_bruto",
        "ticket_promedio",
        "salidas_inventario",
        "valor_devuelto",
        "meta_ventas",
    } <= nombres
    for metrica in modelo.metrics:
        assert metrica.description or metrica.synonyms, metrica.name
        assert metrica.dimensions, metrica.name


def test_las_metricas_de_una_tabla_se_ejecutan(
    modelo: SemanticModel, db: sqlite3.Connection
) -> None:
    for m in modelo.metrics:
        if "." in m.expression or any("." in f for f in m.filters):
            continue  # necesitan JOIN: las arma el motor
        donde = " AND ".join(m.filters) or "1 = 1"
        valor = db.execute(f"SELECT {m.expression} FROM {m.table} WHERE {donde}").fetchone()[0]
        assert valor is not None and valor > 0, m.name


def test_hay_al_menos_dos_roles_con_filtros_u_ocultos(modelo: SemanticModel) -> None:
    con_reglas = [r for r in modelo.security.roles if r.filters or r.hidden_tables]
    assert len(con_reglas) >= 2
    assert any(r.filters for r in con_reglas)
    assert modelo.warnings() == []


def test_las_jerarquias_tienen_mas_de_tres_niveles(modelo: SemanticModel) -> None:
    saltos = {(r.from_.split(".")[0], r.to.split(".")[0]) for r in modelo.relationships}
    cadena = [
        "facturas",
        "sucursales",
        "ciudades",
        "regiones",
    ]
    assert all((a, b) in saltos for a, b in zip(cadena, cadena[1:], strict=False))
    assert ("categorias", "categorias") in saltos
    assert ("empleados", "empleados") in saltos
    texto = modelo.business_context
    for nivel in ("regiones → ciudades → sucursales", "padre_id", "jefe_id"):
        assert nivel in texto


def test_el_ejemplo_de_ventas_sigue_sin_tocarse() -> None:
    assert (EJEMPLO.parents[1] / "ventas" / "semantic-model.yaml").exists()
