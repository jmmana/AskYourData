"""Resolución de entidades contra la base («Bogotá» → las tiendas que coinciden).

Traduce el texto que dijo el usuario en un filtro de dimensión a valores reales de la base. La
búsqueda es un `SELECT DISTINCT ... LIKE` con tope de 20 filas; quien llama la ejecuta pasando
por el guardián y el filtro de rol (`Runner`), así este módulo no ve más de lo que ve el usuario.
Es código puro: sin IA ni red.

- Una coincidencia: el filtro usa el valor real.
- Ninguna en esa columna, pero sí una igual en otra dimensión de la métrica («mayoristas» es un
  canal, no un segmento): el filtro pasa a esa columna.
- Varias: aclaración con las opciones más «Todas».
- Ninguna: mensaje con valores parecidos.

Ignora tildes y mayúsculas: el patrón `LIKE` cambia las vocales y la «n» por `_` y el resultado
se vuelve a filtrar aquí con `normalize`.
"""

import difflib
import re
from collections.abc import Callable, Sequence
from typing import Any

from app.agent.clarify import ALL_OPTION, ENTITY_SLOT_PREFIX, Question
from app.agent.dimensions import tokens
from app.engine.catalog import PlanFilter, normalize
from app.semantic.schema import Column, SemanticModel

SEARCH_LIMIT = 20
_PREFIX_LENGTH = 3
_TEXT_TYPES = ("varchar", "char", "text", "nvarchar", "nchar", "string", "citext")
_ACCENTABLE = set("aeiounc")

# Ejecuta un SELECT ya construido (guardián + ejecutor) y devuelve la primera columna.
Runner = Callable[[str], list[str]]


class EntityQuestion(Exception):
    """Hay que preguntar: varios valores coinciden o ninguno."""

    def __init__(self, question: Question) -> None:
        super().__init__(question.question)
        self.question = question


def text_column(model: SemanticModel, field: str) -> Column | None:
    table_name, _, column_name = field.rpartition(".")
    table = next((t for t in model.tables if t.name == table_name), None)
    column = next((c for c in table.columns if c.name == column_name), None) if table else None
    if column is None or column.role != "dimension":
        return None
    if column.type is not None and not column.type.lower().startswith(_TEXT_TYPES):
        return None
    return column


def like_pattern(term: str) -> str:
    """Patrón `LIKE` sin tildes ni mayúsculas, listo para ir entre comillas simples."""
    chars = []
    for ch in normalize(term):
        if ch in _ACCENTABLE or ch in "%_\\" or not ch.isascii():
            chars.append("_")
        elif ch == "'":
            chars.append("''")
        else:
            chars.append(ch)
    return f"%{''.join(chars)}%"


def search_sql(field: str, term: str, limit: int = SEARCH_LIMIT) -> str:
    return (
        f"SELECT DISTINCT {field} FROM {field.rpartition('.')[0]} "
        f"WHERE LOWER({field}) LIKE '{like_pattern(term)}' ORDER BY {field} LIMIT {limit}"
    )


def sample_sql(field: str, limit: int = SEARCH_LIMIT) -> str:
    return (
        f"SELECT DISTINCT {field} FROM {field.rpartition('.')[0]} "
        f"WHERE {field} IS NOT NULL ORDER BY {field} LIMIT {limit}"
    )


def find_matches(field: str, term: str, run: Runner) -> list[str]:
    """Valores reales de `field` que contienen `term` (sin tildes ni mayúsculas), máx. 20."""
    wanted = normalize(term)
    seen: dict[str, str] = {}
    for value in run(search_sql(field, term)):
        if isinstance(value, str) and wanted in normalize(value):
            seen.setdefault(value, value)
    return list(seen)


def similar_values(field: str, term: str, run: Runner) -> list[str]:
    """Valores parecidos a `term`: primero por prefijo y, si no hay, entre una muestra."""
    wanted = normalize(term)
    prefix = wanted[:_PREFIX_LENGTH]
    pool = run(search_sql(field, prefix)) if len(prefix) == _PREFIX_LENGTH else []
    if not pool:
        pool = run(sample_sql(field))
    by_norm = {normalize(v): v for v in pool if isinstance(v, str)}
    close = difflib.get_close_matches(wanted, list(by_norm), n=5, cutoff=0.5)
    return [by_norm[c] for c in close]


def _same_words(value: str, term: str) -> bool:
    """Iguales salvo tildes, mayúsculas y plural: «mayoristas» ~ «MAYORISTA»."""
    left, right = tokens(value), tokens(term)
    return len(left) == len(right) > 0 and all(a & b for a, b in zip(left, right, strict=True))


def equal_values(field: str, term: str, run: Runner) -> list[str]:
    """Valores de `field` iguales a `term`, también si uno está en singular y el otro en plural."""
    found: dict[str, None] = {}
    for text in dict.fromkeys([term, *_singulars(term)]):
        found.update(dict.fromkeys(v for v in find_matches(field, text, run)))
    return [value for value in found if _same_words(value, term)]


# «aprobado» y «aprobada», «activo» y «activa». Otras palabras cambian de sentido con la última
# letra: «Mario» no es «María».
_AGREES = re.compile(r"(.*(?:ad|id|iv))[oa]s?")

# Formas de decir lo mismo que ningún parecido de letras encuentra: «en línea» es `ONLINE`.
_ONLINE = {"online", "en linea", "internet", "web", "virtual", "digital", "ecommerce", "e-commerce"}
_ONLINE_TERMS = _ONLINE | {"linea", "por internet", "on line", "on-line", "la web", "pagina web"}


def agreeing_values(field: str, term: str, run: Runner) -> list[str]:
    """Valores de una columna de categorías que dicen lo mismo que `term` con otra palabra: el
    género («APROBADO» → «APROBADA») o la venta en línea («internet» → «ONLINE»).

    Con `SEARCH_LIMIT` valores o más no es una lista de categorías, y no se busca."""
    text = normalize(term).strip()
    wanted = _AGREES.fullmatch(text)
    if wanted is None and text not in _ONLINE_TERMS:
        return []
    values = [v for v in run(sample_sql(field)) if isinstance(v, str)]
    if len(values) >= SEARCH_LIMIT:
        return []
    if text in _ONLINE_TERMS:
        return [value for value in values if normalize(value) in _ONLINE]
    assert wanted is not None
    found = ((value, _AGREES.fullmatch(normalize(value))) for value in values)
    return [value for value, match in found if match and match[1] == wanted[1]]


def _singulars(term: str) -> list[str]:
    words = tokens(term)
    return sorted(words[0], key=len, reverse=True) if len(words) == 1 else []


def _relocate(
    model: SemanticModel, item: PlanFilter, term: str, others: Sequence[str], run: Runner
) -> PlanFilter | None:
    """El filtro con el valor real, en su columna o en la única otra que lo tiene."""
    own = equal_values(item.field, term, run) or agreeing_values(item.field, term, run)
    if own:
        return PlanFilter(item.field, "=", own[0]) if len(own) == 1 else None
    hits = [
        PlanFilter(field, "=", value)
        for field in others
        if field != item.field and text_column(model, field) is not None
        for value in equal_values(field, term, run)
    ]
    return hits[0] if len(hits) == 1 else None


# «la tienda de Bogotá», «the Bogotá store»: un solo lugar, no toda la ciudad.
_ONE = r"(?:el|la|del|al|un|una|the|a)"
_OF = r"(?:de|del|en|of|in|at)"


def _names_one(question: str, term: str, value: str) -> bool:
    noun, name = re.escape(normalize(term)), re.escape(normalize(value))
    pattern = rf"\b{_ONE} (?:{noun} (?:{_OF} )?{name}|{name} {noun})\b"
    return bool(noun and name and re.search(pattern, normalize(question)))


def _singular(term: str) -> list[str]:
    """«tiendas» → «tienda», «locales» → «local» (y «locale», que no estorba)."""
    return [term[: -len(end)] for end in ("es", "s") if term.endswith(end)] or [term]


def _nouns(model: SemanticModel, field: str, synonyms: Sequence[str]) -> list[str]:
    """Cómo se nombra un solo valor de la columna: sus sinónimos y los de su tabla, en singular."""
    name = field.rpartition(".")[0]
    tables = [t for t in model.tables if t.name == name]
    return [*synonyms, *(s for t in tables for n in (t.name, *t.synonyms) for s in _singular(n))]


def single_entity_field(
    model: SemanticModel, item: PlanFilter, question: str, others: Sequence[str], run: Runner
) -> str | None:
    """Dimensión de `others` a la que se refiere «la tienda de Bogotá» si la IA filtró por ciudad.

    Solo si la pregunta usa en singular un sinónimo de esa columna o de su tabla junto al valor, y
    hay valores suyos que lo contienen. «Las tiendas de Bogotá» y «ventas en Bogotá»
    siguen por ciudad.
    """
    if (
        item.op not in ("=", "contains")
        or not isinstance(item.value, str)
        or not item.value.strip()
    ):
        return None
    for field in others:
        column = text_column(model, field)
        if field == item.field or column is None:
            continue
        named = any(
            _names_one(question, term, item.value) for term in _nouns(model, field, column.synonyms)
        )
        if named and find_matches(field, item.value, run):
            # Si el valor es solo parte de los de su columna («Bogotá» en «Bogotá Andino»), el
            # filtro ya va por tienda: moverlo a la ciudad las sumaría todas sin preguntar.
            own = find_matches(item.field, item.value, run)
            whole = any(normalize(value) == normalize(item.value) for value in own)
            return None if own and not whole else field
    return None


def _no_match(label: str, term: str, similar: Sequence[str], field: str) -> Question:
    slot = f"{ENTITY_SLOT_PREFIX}{field}"
    if similar:
        shown = ", ".join(f"«{v}»" for v in similar)
        text = f"No encontré «{term}» en {label}. Valores parecidos: {shown}. ¿Cuál quieres?"
        return Question(text, list(similar), slot)
    return Question(f"No encontré «{term}» en {label}. ¿Con qué valor quieres filtrar?", [], slot)


def _several(label: str, term: str, matches: Sequence[str], field: str) -> Question:
    text = f"«{term}» coincide con {len(matches)} valores de {label}. ¿Cuál quieres?"
    return Question(text, [*matches, ALL_OPTION], f"{ENTITY_SLOT_PREFIX}{field}")


def _label(column: Column) -> str:
    return (column.synonyms[0] if column.synonyms else column.name).lower()


def _resolve_list(field: str, values: Sequence[Any], label: str, run: Runner) -> PlanFilter:
    """Cada texto de una lista («Chipichape y Buenavista») con su valor real.

    Un `IN` con un nombre incompleto no falla: deja esa tienda fuera del total sin avisar.
    """
    if len(values) > SEARCH_LIMIT:  # cada texto es una consulta
        return PlanFilter(field, "in", list(values))
    real: dict[Any, None] = {}
    for value in values:
        term = value.strip() if isinstance(value, str) else ""
        if not term:
            real[value] = None
            continue
        matches = find_matches(field, term, run)
        exact = [m for m in matches if normalize(m) == normalize(term)]
        found = exact if len(exact) == 1 else matches
        if len(found) > 1:
            raise EntityQuestion(_several(label, term, found, field))
        if not found:
            raise EntityQuestion(_no_match(label, term, similar_values(field, term, run), field))
        real[found[0]] = None
    return PlanFilter(field, "in", list(real))


def resolve_filters(
    model: SemanticModel,
    filters: Sequence[PlanFilter],
    run: Runner,
    dimensions: Sequence[str] = (),
) -> tuple[PlanFilter, ...]:
    """Reemplaza el texto de los filtros de igualdad, `contains` e `in` por valores reales.

    Espera filtros ya verificados (`field` es `tabla.columna`). Lanza `EntityQuestion` si hay que
    preguntar. Los demás filtros pasan sin cambios. `dimensions` son las otras columnas donde se
    puede buscar un valor que la IA puso en la columna equivocada.
    """
    resolved: list[PlanFilter] = []
    for item in filters:
        term = item.value.strip() if isinstance(item.value, str) else ""
        column = text_column(model, item.field)
        if item.op == "in" and isinstance(item.value, list) and column is not None:
            resolved.append(_resolve_list(item.field, item.value, _label(column), run))
            continue
        if item.op not in ("=", "contains") or not term or column is None:
            resolved.append(item)
            continue
        label = _label(column)
        matches = find_matches(item.field, term, run)
        if item.op == "=":
            exact = [m for m in matches if normalize(m) == normalize(term)]
            matches = exact if len(exact) == 1 else matches
        if len(matches) == 1:
            resolved.append(PlanFilter(item.field, "=", matches[0]))
        elif matches:
            raise EntityQuestion(_several(label, term, matches, item.field))
        elif (moved := _relocate(model, item, term, dimensions, run)) is not None:
            resolved.append(moved)
        else:
            similar = similar_values(item.field, term, run)
            raise EntityQuestion(_no_match(label, term, similar, item.field))
    return tuple(resolved)
