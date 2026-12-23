"""Notas del modelo en el contexto de la IA (docs/adr/0009-diagramas-notas-y-comentarios.md).

Una nota se suma a la descripción de su tabla o columna, así que hereda lo que ya se aplica a las
descripciones: se envía como dato no confiable y cuenta para elegir qué entra en el prompt.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import ModelNote
from app.semantic.schema import SemanticModel


def with_notes(
    session: Session, datasource_id: uuid.UUID, model: SemanticModel, role: str | None
) -> SemanticModel:
    """El modelo con las notas de la fuente que ese rol puede ver; el guardado no cambia.

    Se ignoran las de un destino que ya no existe. Una nota sobre una relación va en la columna de
    origen, y solo si las dos puntas son visibles: el texto puede nombrar a cualquiera de ellas.
    """
    notes = session.scalars(
        select(ModelNote)
        .where(ModelNote.datasource_id == datasource_id)
        .order_by(ModelNote.created_at, ModelNote.id)
    ).all()
    if not notes:
        return model
    name = role or model.security.default_role
    found = next((r for r in model.security.roles if r.name == name), None)
    hidden = set(found.hidden_tables) if found else set()
    copy = model.model_copy(deep=True)
    tables = {t.name: t for t in copy.tables if t.name not in hidden}
    columns = {f"{t.name}.{c.name}": c for t in tables.values() for c in t.columns if not c.hidden}
    relations = {f"{r.from_}->{r.to}": (r.from_, r.to) for r in copy.relationships}
    for note in notes:
        text = note.text
        if note.target_kind == "relationship":
            origin, target = relations.get(note.target_ref, ("", ""))
            if target not in columns:
                continue
            item, text = columns.get(origin), f"relación con {target}: {text}"
        elif note.target_kind == "column":
            item = columns.get(note.target_ref)
        else:
            table = tables.get(note.target_ref)
            if table is not None:
                table.description = _join(table.description, text)
            continue
        if item is not None:
            item.description = _join(item.description, text)
    return copy


def _join(description: str | None, note: str) -> str:
    return f"{description} · Nota: {note}" if description else f"Nota: {note}"
