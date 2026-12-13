"""Hechos deterministas de un resultado tabular (ADR 0010).

El análisis del turno solo puede afirmar lo que este módulo calcula: el modelo redacta, no
calcula. El módulo es puro (sin base de datos, sin red, sin IA) y trabaja sobre las filas que
**ya pasaron** por el guardián y los filtros por rol; las columnas ocultas se descartan además
aquí por defensa (`hidden`). Cada hecho trae su valor y las celdas de las que sale
(`Cell(row, column)`, con `row` base 0), para que cada cifra del texto se pueda comprobar.

Hechos: filas y nulos, máximo y mínimo (con empates), participación del top N, variación contra
la fila anterior (la variación porcentual reutiliza `compare.variation`), tendencia y picos.
Las columnas temporales (fechas ISO) se ordenan por fecha antes de calcular tendencia y picos.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from math import sqrt
from typing import Any, Final, Literal

from app.engine.compare import variation

FactKind = Literal["rows", "nulls", "max", "min", "top_share", "change", "trend", "peak"]

TOP_N: Final = 3
PEAK_Z: Final = 2.0
MIN_TREND_POINTS: Final = 3
MIN_PEAK_POINTS: Final = 5
FLAT_PCT: Final = 1.0
"""Una tendencia con variación total menor a este porcentaje se considera estable."""


@dataclass(frozen=True, slots=True)
class Cell:
    """Una celda del resultado: fila base 0 (en el orden recibido) y nombre de columna."""

    row: int
    column: str


@dataclass(frozen=True, slots=True)
class Fact:
    """Un hecho comprobable. `value` es la cifra principal; `detail` trae las cifras de apoyo."""

    kind: FactKind
    column: str | None
    value: float | None
    label: str | None
    cells: tuple[Cell, ...]
    detail: dict[str, float | str | None]


def compute_facts(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    hidden: frozenset[str] = frozenset(),
) -> list[Fact]:
    """Calcula los hechos de un resultado. Resultado vacío: lista vacía."""
    keep = [i for i, name in enumerate(columns) if name not in hidden]
    names = [columns[i] for i in keep]
    data = [[row[i] for i in keep] for row in rows]
    if not data or not names:
        return []

    facts: list[Fact] = [
        Fact("rows", None, float(len(data)), None, (), {}),
    ]
    measures = [j for j in range(len(names)) if _is_numeric_column(data, j)]
    label_col = next((j for j in range(len(names)) if j not in measures), None)

    for j in range(len(names)):
        missing = [Cell(i, names[j]) for i, row in enumerate(data) if row[j] is None]
        if missing:
            facts.append(Fact("nulls", names[j], float(len(missing)), None, tuple(missing), {}))

    order = _order(data, label_col)
    for j in measures:
        facts.extend(_measure_facts(names, data, j, label_col, order))
    return facts


# --------------------------------------------------------------------------- ayudas


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _is_numeric_column(data: list[list[Any]], j: int) -> bool:
    values = [row[j] for row in data if row[j] is not None]
    return bool(values) and all(_num(v) is not None for v in values)


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value[:10]) if len(value) >= 10 else None
        except ValueError:
            return None
    return None


def _order(data: list[list[Any]], label_col: int | None) -> list[int]:
    """Índices de fila en orden cronológico si la etiqueta es una fecha; si no, el recibido."""
    indices = list(range(len(data)))
    if label_col is None:
        return indices
    dates = [_as_date(row[label_col]) for row in data]
    if any(d is None for d in dates):
        return indices
    return sorted(indices, key=lambda i: (dates[i] or date.min, i))


def _label(data: list[list[Any]], label_col: int | None, i: int) -> str | None:
    if label_col is None or data[i][label_col] is None:
        return None
    return str(data[i][label_col])


def _cells(names: list[str], label_col: int | None, i: int, j: int) -> list[Cell]:
    cells = [Cell(i, names[j])]
    if label_col is not None:
        cells.insert(0, Cell(i, names[label_col]))
    return cells


# --------------------------------------------------------------------------- por medida


def _measure_facts(
    names: list[str],
    data: list[list[Any]],
    j: int,
    label_col: int | None,
    order: list[int],
) -> list[Fact]:
    column = names[j]
    present = [(i, v) for i in order if (v := _num(data[i][j])) is not None]
    if not present:
        return []
    facts: list[Fact] = []

    top = max(v for _, v in present)
    low = min(v for _, v in present)
    for kind, target in (("max", top), ("min", low)):
        tied = [i for i, v in present if v == target]
        facts.append(
            Fact(
                kind,  # type: ignore[arg-type]
                column,
                target,
                _label(data, label_col, tied[0]),
                tuple(c for i in tied for c in _cells(names, label_col, i, j)),
                {"ties": float(len(tied))},
            )
        )
        if len(present) == 1:
            break  # una fila: máximo y mínimo serían el mismo hecho

    facts.extend(_top_share(names, data, j, label_col, present))
    if len(present) >= 2:
        facts.append(_change(names, data, j, label_col, present))
    if len(present) >= MIN_TREND_POINTS:
        facts.append(_trend(names, data, j, label_col, present))
    if len(present) >= MIN_PEAK_POINTS:
        facts.extend(_peaks(names, data, j, label_col, present))
    return facts


def _top_share(
    names: list[str],
    data: list[list[Any]],
    j: int,
    label_col: int | None,
    present: list[tuple[int, float]],
) -> list[Fact]:
    """Participación del top N sobre el total. Solo con valores no negativos y total > 0."""
    values = [v for _, v in present]
    total = sum(values)
    if len(present) <= TOP_N or total <= 0 or min(values) < 0:
        return []
    ranked = sorted(present, key=lambda p: (-p[1], p[0]))[:TOP_N]
    part = sum(v for _, v in ranked)
    cells = tuple(c for i, _ in ranked for c in _cells(names, label_col, i, j))
    labels = ", ".join(str(_label(data, label_col, i)) for i, _ in ranked)
    return [
        Fact(
            "top_share",
            names[j],
            part / total * 100,
            labels if label_col is not None else None,
            cells,
            {"n": float(TOP_N), "top_sum": part, "total": total},
        )
    ]


def _change(
    names: list[str],
    data: list[list[Any]],
    j: int,
    label_col: int | None,
    present: list[tuple[int, float]],
) -> Fact:
    """Variación de la última fila contra la anterior (en orden cronológico si hay fechas)."""
    (prev_i, prev), (last_i, last) = present[-2], present[-1]
    difference, pct, note = variation(last, prev)
    return Fact(
        "change",
        names[j],
        pct,
        _label(data, label_col, last_i),
        tuple(_cells(names, label_col, prev_i, j) + _cells(names, label_col, last_i, j)),
        {
            "value": last,
            "previous_value": prev,
            "difference": difference,
            "previous_label": _label(data, label_col, prev_i),
            "note": note,
        },
    )


def _trend(
    names: list[str],
    data: list[list[Any]],
    j: int,
    label_col: int | None,
    present: list[tuple[int, float]],
) -> Fact:
    """Dirección por pendiente de mínimos cuadrados; la cifra es el cambio primero → último."""
    ys = [v for _, v in present]
    n = len(ys)
    mean_x = (n - 1) / 2
    mean_y = sum(ys) / n
    slope = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(ys)) / sum(
        (x - mean_x) ** 2 for x in range(n)
    )
    _, pct, _ = variation(ys[-1], ys[0])
    if pct is not None and abs(pct) < FLAT_PCT:
        direction = "flat"
    elif slope > 0:
        direction = "up"
    elif slope < 0:
        direction = "down"
    else:
        direction = "flat"
    first_i, last_i = present[0][0], present[-1][0]
    return Fact(
        "trend",
        names[j],
        pct,
        direction,
        tuple(_cells(names, label_col, first_i, j) + _cells(names, label_col, last_i, j)),
        {"first": ys[0], "last": ys[-1], "slope": slope, "points": float(n)},
    )


def _peaks(
    names: list[str],
    data: list[list[Any]],
    j: int,
    label_col: int | None,
    present: list[tuple[int, float]],
) -> list[Fact]:
    """Valores a `PEAK_Z` desviaciones o más de la media (picos y valles). Sin varianza: nada."""
    ys = [v for _, v in present]
    mean = sum(ys) / len(ys)
    std = sqrt(sum((y - mean) ** 2 for y in ys) / len(ys))
    if std == 0:
        return []
    found: list[Fact] = []
    for i, v in present:
        z = (v - mean) / std
        if abs(z) >= PEAK_Z:
            found.append(
                Fact(
                    "peak",
                    names[j],
                    v,
                    _label(data, label_col, i),
                    tuple(_cells(names, label_col, i, j)),
                    {"z": z, "mean": mean, "direction": "high" if z > 0 else "low"},
                )
            )
    return found
