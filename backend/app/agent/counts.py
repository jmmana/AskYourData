"""«¿Cuántos productos…?» cuenta productos, no las filas de otra tabla.

Un producto bajo el mínimo en tres bodegas son tres filas de `inventario`. `COUNT(*)` ahí no falla:
da una cifra mayor que la real. Se cambia por `COUNT(DISTINCT ...)` sin volver a llamar a la IA.
"""

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.agent.dimensions import tokens
from app.engine.catalog import normalize
from app.semantic.schema import SemanticModel, Table

_HOW_MANY = re.compile(
    r"\b(?:cuant[oa]s|how many|(?:numero|cantidad) de|number of)\s+"
    r"(?:(?:distint|diferent|different|distinct|unique|unic)\w*\s+)?(.+)"
)
# Agrupar por el nombre es listar cada cosa, y ahí la cuenta es de lo demás.
_NAMES = {"nombre", "name", "descripcion", "description", "titulo", "title"}


def count_distinct(sql: str, model: SemanticModel, question: str, dialect: str) -> str:
    """`sql` contando una vez cada cosa por la que pregunta, o el mismo texto si no hay certeza."""
    found = _HOW_MANY.search(normalize(question))
    if found is None:
        return sql
    asked = [table for table in model.tables if _starts_with(found[1], table)]
    if len(asked) != 1:
        return sql
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except SqlglotError:
        return sql
    if not isinstance(tree, exp.Select) or tree.args.get("having") or tree.args.get("with_"):
        return sql
    sources = _sources(tree)
    key = _key(sources, asked[0], model) if sources else None
    if key is None or _lists_each_one(tree, key):
        return sql
    counts = [
        node
        for node in tree.find_all(exp.Count)
        if node.find_ancestor(exp.Select) is tree and node.find_ancestor(exp.Window) is None
    ]
    if not counts or not all(_counts_rows(node, key) for node in counts):
        return sql
    for node in counts:
        node.set("this", exp.Distinct(expressions=[key.copy()]))
        node.set("big_int", None)
    return tree.sql(dialect=dialect)


def _starts_with(text: str, table: Table) -> bool:
    words = tokens(text)
    for term in (table.name.replace("_", " "), *table.synonyms):
        wanted = tokens(term)
        same = all(a & b for a, b in zip(words, wanted, strict=False))
        if wanted and len(words) >= len(wanted) and same:
            return True
    return False


def _sources(select: exp.Select) -> dict[str, str] | None:
    """Alias → tabla de la consulta; `None` si lee de otra consulta."""
    start = select.args.get("from_") or select.args.get("from")
    if start is None:
        return None
    nodes = [start.this, *(join.this for join in select.args.get("joins") or [])]
    if not all(isinstance(node, exp.Table) for node in nodes):
        return None
    return {node.alias_or_name: node.name.lower() for node in nodes}


def _key(sources: dict[str, str], asked: Table, model: SemanticModel) -> exp.Column | None:
    """La columna que identifica lo que se cuenta; `None` si no hace falta o no es única."""
    name = asked.name.lower()
    if set(sources.values()) == {name}:
        return None  # una fila por registro
    own = [alias for alias, table in sources.items() if table == name]
    if own:
        if len(own) != 1 or len(asked.primary_key) != 1:
            return None
        return exp.column(asked.primary_key[0], own[0])
    links = [
        (alias, relation.from_.rpartition(".")[2])
        for alias, table in sources.items()
        for relation in model.relationships
        if relation.from_.rpartition(".")[0].lower() == table
        and relation.to.rpartition(".")[0].lower() == name
    ]
    if len(links) != 1:
        return None
    alias, column = links[0]
    return exp.column(column, alias if len(sources) > 1 else None)


def _lists_each_one(select: exp.Select, key: exp.Column) -> bool:
    group = select.args.get("group")
    if group is None:
        return False
    names = {key.name.lower(), *_NAMES}
    return any(
        isinstance(item, exp.Literal)
        or any(column.name.lower() in names for column in item.find_all(exp.Column))
        for item in group.expressions
    )


def _counts_rows(node: exp.Count, key: exp.Column) -> bool:
    counted = node.this
    if isinstance(counted, exp.Star | exp.Literal):
        return True
    return isinstance(counted, exp.Column) and counted.name.lower() == key.name.lower()
