"""Qué resultados cuentan como iguales al esperado."""

from typing import Any

import pytest

from app.eval.golden import _coinciden


@pytest.mark.parametrize(
    ("obtenido", "esperado", "ordenado", "iguales"),
    [
        # Las columnas de texto pueden venir en otro orden.
        (
            [["Hogar", "Andina", 5], ["Moda", "Caribe", 7]],
            [["Caribe", "Moda", 7], ["Andina", "Hogar", 5]],
            False,
            True,
        ),
        ([["Andina", 5]], [[5, "Andina"]], False, True),
        # Reordenar es para todas las filas a la vez, no fila por fila.
        (
            [["Hogar", "Andina", 5], ["Caribe", "Moda", 7]],
            [["Andina", "Hogar", 5], ["Caribe", "Moda", 7]],
            False,
            False,
        ),
        # Las numéricas no son intercambiables: ventas y meta.
        ([["Cali", 10, 20]], [["Cali", 20, 10]], False, False),
        ([["Hogar", "Andina", 5]], [["Andina", "Hogar", 6]], False, False),
        ([["Andina", 5], [None, 0]], [["Andina", 5]], False, False),
        ([["a", 1], ["b", 2]], [["b", 2], ["a", 1]], True, False),
        ([["Andina", 5]], [["Andina", 5, 1]], False, False),
        ([], [], False, True),
    ],
)
def test_coinciden(
    obtenido: list[list[Any]], esperado: list[list[Any]], ordenado: bool, iguales: bool
) -> None:
    assert _coinciden(obtenido, esperado, ordenado) is iguales


def test_las_cifras_en_otro_orden_solo_si_el_caso_lo_acepta() -> None:
    assert _coinciden([["Cali", 10, 20]], [["Cali", 20, 10]], False, libre=True)
    assert not _coinciden([["Cali", 10, 21]], [["Cali", 20, 10]], False, libre=True)
