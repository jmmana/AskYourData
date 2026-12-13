from app.engine.facts import Cell, Fact, compute_facts


def _by(facts: list[Fact], kind: str, column: str | None = None) -> list[Fact]:
    return [f for f in facts if f.kind == kind and (column is None or f.column == column)]


def test_resultado_vacio_no_da_hechos() -> None:
    assert compute_facts(["a"], []) == []


def test_una_fila_solo_filas_y_un_extremo() -> None:
    facts = compute_facts(["ciudad", "total"], [["Bogotá", 10]])
    assert [f.kind for f in facts] == ["rows", "max"]
    assert _by(facts, "max")[0].label == "Bogotá"


def test_maximo_minimo_y_celdas() -> None:
    rows = [["A", 5], ["B", 9], ["C", 2]]
    facts = compute_facts(["ciudad", "total"], rows)
    top = _by(facts, "max")[0]
    low = _by(facts, "min")[0]
    assert (top.value, top.label) == (9, "B")
    assert top.cells == (Cell(1, "ciudad"), Cell(1, "total"))
    assert (low.value, low.label) == (2, "C")


def test_empates_listan_todas_las_celdas() -> None:
    facts = compute_facts(["k", "v"], [["A", 7], ["B", 7], ["C", 1]])
    top = _by(facts, "max")[0]
    assert top.detail["ties"] == 2
    assert top.label == "A"
    assert {c.row for c in top.cells} == {0, 1}


def test_participacion_top_n() -> None:
    rows = [["A", 50], ["B", 30], ["C", 10], ["D", 6], ["E", 4]]
    share = _by(compute_facts(["k", "v"], rows), "top_share")[0]
    assert share.value == 90
    assert share.label == "A, B, C"
    assert share.detail["total"] == 100


def test_sin_participacion_con_pocas_filas_o_negativos() -> None:
    assert not _by(compute_facts(["k", "v"], [["A", 1], ["B", 2], ["C", 3]]), "top_share")
    rows = [["A", 5], ["B", -1], ["C", 3], ["D", 2]]
    assert not _by(compute_facts(["k", "v"], rows), "top_share")


def test_variacion_contra_la_fila_anterior() -> None:
    facts = compute_facts(["mes", "v"], [["2026-10-01", 100], ["2026-11-01", 112]])
    change = _by(facts, "change")[0]
    assert round(change.value or 0, 6) == 12
    assert change.detail["difference"] == 12
    assert change.detail["previous_label"] == "2026-10-01"


def test_variacion_sin_periodo_anterior_no_existe() -> None:
    assert not _by(compute_facts(["mes", "v"], [["2026-10-01", 100]]), "change")


def test_variacion_con_anterior_cero_explica() -> None:
    change = _by(compute_facts(["mes", "v"], [["2026-10-01", 0], ["2026-11-01", 5]]), "change")[0]
    assert change.value is None
    assert change.detail["note"]


def test_orden_cronologico_aunque_lleguen_desordenadas() -> None:
    rows = [["2026-11-01", 120], ["2026-09-01", 80], ["2026-10-01", 100]]
    facts = compute_facts(["mes", "v"], rows)
    trend = _by(facts, "trend")[0]
    assert trend.label == "up"
    assert round(trend.value or 0, 6) == 50
    assert _by(facts, "change")[0].label == "2026-11-01"


def test_tendencia_baja_y_estable() -> None:
    down = _by(compute_facts(["m", "v"], [["a", 9], ["b", 6], ["c", 3]]), "trend")[0]
    assert down.label == "down"
    flat = _by(compute_facts(["m", "v"], [["a", 100], ["b", 100.5], ["c", 100]]), "trend")[0]
    assert flat.label == "flat"


def test_tendencia_exige_tres_puntos() -> None:
    assert not _by(compute_facts(["m", "v"], [["a", 1], ["b", 2]]), "trend")


def test_picos() -> None:
    rows = [[str(i), 10] for i in range(9)] + [["pico", 100]]
    peaks = _by(compute_facts(["k", "v"], rows), "peak")
    assert [p.label for p in peaks] == ["pico"]
    assert peaks[0].detail["direction"] == "high"


def test_sin_picos_con_varianza_cero() -> None:
    assert not _by(compute_facts(["k", "v"], [[str(i), 5] for i in range(8)]), "peak")


def test_nulos_se_cuentan_y_no_cuentan_como_valor() -> None:
    rows = [["A", None], ["B", 4], ["C", 6]]
    facts = compute_facts(["k", "v"], rows)
    nulls = _by(facts, "nulls")[0]
    assert nulls.value == 1
    assert nulls.cells == (Cell(0, "v"),)
    assert _by(facts, "min")[0].value == 4


def test_columna_oculta_se_descarta() -> None:
    rows = [["A", 1, 999], ["B", 2, 1000]]
    facts = compute_facts(["k", "v", "secreto"], rows, hidden=frozenset({"secreto"}))
    assert all(f.column != "secreto" for f in facts)
    assert all(c.column != "secreto" for f in facts for c in f.cells)


def test_booleanos_y_textos_no_son_medidas() -> None:
    facts = compute_facts(["k", "flag"], [["A", True], ["B", False]])
    assert [f.kind for f in facts] == ["rows"]
