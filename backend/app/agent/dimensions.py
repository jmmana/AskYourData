"""Dimensiones que la pregunta no pide (docs/FLUJO_CONVERSACIONAL.md#el-plan).

Una IA pequeña tiende a agregar dimensiones («sucursal», «canal») a preguntas de total. Aquí se
decide de forma determinista, con los nombres y sinónimos del modelo semántico, cuáles de las
dimensiones del plan nombra realmente el texto de la pregunta.

Si la pregunta sí pide un desglose, pero con una palabra que el modelo no conoce («by channel» y la
columna se llama `canal`), no se descarta nada: responder el total sería contestar otra cosa.
"""

import re
from collections.abc import Sequence

from app.agent.plan import TimeGrain
from app.engine.catalog import Catalog, CatalogError, PlanFilter, normalize
from app.semantic.schema import Metric, SemanticModel

_WORD = re.compile(r"\w+")

# Palabras que anuncian un desglose: «por canal», «by channel», «top 3 brands».
_MARKERS = frozenset({"por", "cada", "by", "per", "each", "top"})
_ARTICLES = frozenset({"el", "la", "los", "las", "cada", "the", "each", "a", "an", "of", "de"})
# Lo que puede seguir a un anuncio sin ser una dimensión: tiempo, giros y comparaciones.
_NOT_DIMENSIONS = frozenset(
    [
        "dia",
        "dias",
        "semana",
        "semanas",
        "mes",
        "meses",
        "trimestre",
        "trimestres",
        "semestre",
        "semestres",
        "ano",
        "anos",
        "hora",
        "fecha",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "quarter",
        "quarters",
        "half",
        "year",
        "years",
        "hour",
        "date",
        "today",
        "yesterday",
        "now",
        "last",
        "this",
        "next",
        "hoy",
        "ayer",
        "ahora",
        "favor",
        "que",
        "ciento",
        "ejemplo",
        "encima",
        "debajo",
        "lo",
        "menos",
        "mas",
        "fin",
        "eso",
        "esto",
        "ello",
        "parte",
        "way",
        "far",
        "then",
        "percent",
        "least",
        "most",
    ]
)


def _forms(word: str) -> frozenset[str]:
    """Singular y plural plausibles de una palabra: «sucursales» ~ «sucursal»."""
    forms = {word}
    if word.endswith("es") and len(word) > 4:
        forms.add(word[:-2])
    if word.endswith("s") and len(word) > 3:
        forms.add(word[:-1])
    return frozenset(forms)


def tokens(text: str) -> list[frozenset[str]]:
    """Las palabras del texto, sin tildes ni mayúsculas, cada una con su singular y plural."""
    return [_forms(word) for word in _WORD.findall(normalize(text))]


def mentions(question: list[frozenset[str]], term: str) -> bool:
    """Si el término (una o varias palabras seguidas) aparece en la pregunta."""
    wanted = tokens(term)
    if not wanted:
        return False
    for start in range(len(question) - len(wanted) + 1):
        window = question[start : start + len(wanted)]
        if all(a & b for a, b in zip(window, wanted, strict=True)):
            return True
    return False


def _metric_terms(metric: Metric) -> set[str]:
    return {normalize(t) for t in [metric.name, metric.label, *metric.synonyms]}


def _asks_unknown_breakdown(question: str, known_terms: Sequence[str]) -> bool:
    """Si la pregunta anuncia un desglose («by X», «top 3 X») y X no es un término conocido."""
    raw = _WORD.findall(normalize(question))
    for i, word in enumerate(raw):
        if word not in _MARKERS:
            continue
        start = i + 1
        while start < len(raw) and (raw[start] in _ARTICLES or raw[start].isdigit()):
            start += 1
        if start == len(raw) or raw[start] in _NOT_DIMENSIONS:
            continue
        following = [_forms(w) for w in raw[start:]]
        if not any(mentions(following[: len(tokens(term))], term) for term in known_terms):
            return True
    return False


def asks_breakdown(question: str) -> bool:
    """Si la pregunta trae alguna palabra que anuncia un desglose («por», «by», «cada»)."""
    return not _MARKERS.isdisjoint(_WORD.findall(normalize(question)))


def _follows_marker(question: str, value: str) -> bool:
    """Si el valor va justo después de un anuncio de desglose: «por gerente regional»."""
    raw = _WORD.findall(normalize(question))
    size = len(tokens(value))
    for i, word in enumerate(raw):
        if word not in _MARKERS:
            continue
        start = i + 1
        while start < len(raw) and raw[start] in _ARTICLES:
            start += 1
        if mentions([_forms(w) for w in raw[start : start + size]], value):
            return True
    return False


def level_as_filter(
    model: SemanticModel, filters: Sequence[PlanFilter], question: str
) -> tuple[PlanFilter, str] | None:
    """El filtro que en realidad es un desglose por un nivel de una jerarquía, y su llave.

    En «ventas por gerente regional», «Gerente regional» es un valor de `empleados.cargo`; usarlo
    como filtro da un total vacío, porque quien vende está dos niveles más abajo. Solo cuenta si la
    tabla se relaciona consigo misma y el modelo declara el valor en `sample_values`: en «ventas por
    WhatsApp» o «vendido por Ana» el filtro es correcto.
    """
    parents = {
        rel.from_.partition(".")[0]: rel.from_
        for rel in model.relationships
        if rel.from_.partition(".")[0] == rel.to.partition(".")[0]
    }
    levels = {
        f"{table.name}.{column.name}": {normalize(str(v)) for v in column.sample_values}
        for table in model.tables
        if table.name in parents
        for column in table.columns
    }
    for item in filters:
        if not isinstance(item.value, str) or item.op not in ("=", "contains"):
            continue
        if normalize(item.value) in levels.get(item.field, ()) and _follows_marker(
            question, item.value
        ):
            return item, parents[item.field.partition(".")[0]]
    return None


_BEST_UNIT = re.compile(
    r"\b(?<!por )(?:que|cual (?:fue |es )?el|mejor|peor|what|which|best|worst)\s+"
    r"(?:(?:mejor|peor|best|worst)\s+)?"
    r"(dia|semana|mes|trimestre|ano|day|week|month|quarter|year)\b"
)
_GRAINS: dict[str, TimeGrain] = {
    "dia": "day",
    "day": "day",
    "semana": "week",
    "week": "week",
    "mes": "month",
    "month": "month",
    "trimestre": "quarter",
    "quarter": "quarter",
    "ano": "year",
    "year": "year",
}


def ranked_grain(question: str) -> TimeGrain | None:
    """La unidad de tiempo que se compara en «¿qué día se vendió más?» o «el mejor mes»."""
    units = {_GRAINS[unit] for unit in _BEST_UNIT.findall(normalize(question))}
    return units.pop() if len(units) == 1 else None


def unknown_breakdown(catalog: Catalog, metrics: Sequence[Metric], question: str) -> Metric | None:
    """La métrica de «ventas por color», si es una sola y el modelo no tiene nada llamado «color».

    La IA a veces responde que no se puede, sin decir qué desgloses sí hay.
    """
    words = tokens(question)
    named = [m for m in metrics if any(mentions(words, term) for term in _metric_terms(m))]
    if len(named) != 1:
        return None
    known = list(_metric_terms(named[0]))
    for dimension in named[0].dimensions:
        if (found := catalog.find_column(named[0], dimension)) is not None:
            table, column = found
            known += [column.name, *column.synonyms, table.name, *table.synonyms]
    return named[0] if _asks_unknown_breakdown(question, known) else None


def unrequested_dimensions(
    catalog: Catalog,
    metric_name: str,
    dimensions: Sequence[str],
    question: str,
    keep: Sequence[str] = (),
    filter_values: Sequence[str] = (),
) -> list[str]:
    """Dimensiones del plan cuyo nombre o sinónimo no aparece en la pregunta.

    Cuenta el nombre y los sinónimos de la columna y, si la columna es de otra tabla que la
    métrica, los de su tabla («por tienda» → `sucursales.nombre`); nunca los términos de la propia
    métrica («ventas»). `keep` son dimensiones heredadas del último plan (preguntas de
    seguimiento): no se descartan. `filter_values` son los valores de los filtros del plan: en
    «vendido por Ana» no hay un desglose. Lo que no se pueda resolver se deja para `Catalog.verify`.
    """
    try:
        metric = catalog.find_metric(metric_name)
    except CatalogError:
        return []
    words = tokens(question)
    own_terms = _metric_terms(metric)
    removed: list[str] = []
    for dimension in dimensions:
        found = catalog.find_column(metric, dimension)
        if found is None or dimension in keep:
            continue
        table, column = found
        terms = [column.name, *column.synonyms]
        if table.name != metric.table:
            terms += [table.name, *table.synonyms]
        if not any(normalize(term) not in own_terms and mentions(words, term) for term in terms):
            removed.append(dimension)
    if removed:
        known = [*own_terms, *filter_values]
        for dimension in metric.dimensions:
            if (column_found := catalog.find_column(metric, dimension)) is not None:
                table, column = column_found
                known += [column.name, *column.synonyms, table.name, *table.synonyms]
        if _asks_unknown_breakdown(question, known):
            return []
    return removed


_LIST_WORDS = 6  # hasta dónde llega una lista de desgloses: «por motivo, canal y proveedor»


def missing_breakdown(model: SemanticModel, metric: Metric, question: str) -> str | None:
    """El desglose que la pregunta pide y la métrica no admite: `proveedores.nombre`.

    La IA a veces lo cambia por uno parecido de la métrica (la marca en vez del proveedor). Al
    quitar ese, la respuesta saldría sin el proveedor y sin decirlo.
    """
    raw = _WORD.findall(normalize(question))
    tables = {table.name: table for table in model.tables}
    covered = {metric.table, *(d.partition(".")[0] for d in metric.dimensions)}
    known = list(_metric_terms(metric))
    for name in covered & tables.keys():
        known += [name, *tables[name].synonyms]
        for column in tables[name].columns:
            known += [column.name, *column.synonyms]
    for i, word in enumerate(raw):
        if word not in _MARKERS:
            continue
        listed = [_forms(w) for w in raw[i + 1 : i + 1 + _LIST_WORDS]]
        for table in model.tables:
            columns = [c for c in table.columns if c.role == "dimension" and not c.hidden]
            if table.name in covered or not columns:
                continue
            for term in (table.name, *table.synonyms):
                if mentions(listed, term) and not any(mentions(tokens(term), k) for k in known):
                    named = next((c for c in columns if c.name == "nombre"), columns[0])
                    return f"{table.name}.{named.name}"
    return None
