"""Diagramas del modelo, notas para la IA y comentarios (docs/API.md#diagramas-del-modelo)."""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.api.preview import load_model
from app.db.models import Diagram, ModelComment, ModelNote, User
from app.db.session import get_session
from app.security.auth import get_current_user, require_admin
from app.security.grants import GrantError, resolve_access
from app.semantic.schema import SemanticModel

router = APIRouter(prefix="/datasources/{datasource_id}", tags=["diagramas del modelo"])

SessionDep = Annotated[Session, Depends(get_session)]
UserDep = Annotated[User, Depends(get_current_user)]
# Hoy «editor del modelo» es el administrador (publicar el modelo exige require_admin).
EDITOR = [Depends(require_admin)]

NOTE_MAX = 2000
COMMENT_MAX = 2000
TargetKind = Literal["table", "column", "relationship"]


class Position(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float
    y: float


class Layout(BaseModel):
    """Disposición: posiciones por tabla y la vista (zoom, desplazamiento...) sin esquema fijo."""

    model_config = ConfigDict(extra="forbid")

    positions: dict[str, Position] = Field(default_factory=dict, max_length=500)
    view: dict[str, Any] = Field(default_factory=dict)


Name = Annotated[str, Field(min_length=1, max_length=255)]
TableList = Annotated[list[str], Field(max_length=500)]


class DiagramCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    tables: TableList = []
    layout: Layout | None = None


class DiagramUpdate(BaseModel):
    """Renombrar, cambiar las tablas mostradas o guardar la disposición (todo opcional)."""

    model_config = ConfigDict(extra="forbid")

    name: Name | None = None
    tables: TableList | None = None
    layout: Layout | None = None


class DiagramOut(BaseModel):
    id: uuid.UUID
    datasource_id: uuid.UUID
    name: str
    tables: list[str]
    layout: Layout
    created_by: uuid.UUID | None
    created_at: datetime
    updated_at: datetime


class TargetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_kind: TargetKind
    target_ref: str = Field(
        min_length=1,
        max_length=600,
        description="`tabla`, `tabla.columna` o `origen.col->destino.col`",
    )


class NoteCreate(TargetIn):
    text: str = Field(min_length=1, max_length=NOTE_MAX)


class NoteUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=NOTE_MAX)


class NoteOut(BaseModel):
    id: uuid.UUID
    datasource_id: uuid.UUID
    target_kind: TargetKind
    target_ref: str
    text: str
    created_by: uuid.UUID | None
    created_at: datetime
    updated_at: datetime


class CommentCreate(TargetIn):
    text: str = Field(min_length=1, max_length=COMMENT_MAX)


class ReplyCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=COMMENT_MAX)


class CommentOut(BaseModel):
    id: uuid.UUID
    datasource_id: uuid.UUID
    target_kind: TargetKind
    target_ref: str
    parent_id: uuid.UUID | None
    text: str
    resolved: bool
    resolved_by: uuid.UUID | None
    resolved_at: datetime | None
    created_by: uuid.UUID | None
    author: str | None = Field(description="Correo de quien lo escribió; null si ya no existe")
    created_at: datetime


class ThreadOut(CommentOut):
    replies: list[CommentOut]


def _now() -> datetime:
    return datetime.now(UTC)


class _Ctx:
    """Modelo vigente y tablas que el rol del usuario oculta en esta fuente."""

    def __init__(self, session: Session, user: User, datasource_id: uuid.UUID) -> None:
        datasource, self.model, _ = load_model(session, datasource_id)
        try:
            access = resolve_access(session, user, datasource, self.model)
        except GrantError as exc:
            raise ApiError(exc.status_code, exc.code, exc.message) from exc
        role = next((r for r in self.model.security.roles if r.name == access.role), None)
        self.hidden = set(role.hidden_tables) if role else set()
        self.tables = {t.name: {c.name for c in t.columns} for t in self.model.tables}

    def visible_table(self, name: str) -> bool:
        return name in self.tables and name not in self.hidden

    def target_tables(self, kind: str, ref: str) -> list[str]:
        if kind == "table":
            return [ref]
        if kind == "column":
            return [ref.split(".", 1)[0]]
        return [side.split(".", 1)[0] for side in ref.split("->")]

    def target_visible(self, kind: str, ref: str) -> bool:
        return all(t not in self.hidden for t in self.target_tables(kind, ref))

    def validate_target(self, kind: str, ref: str) -> None:
        """Error 422 en español si el destino no existe (o está oculto) en el modelo vigente."""
        if not self._exists(self.model, kind, ref) or not self.target_visible(kind, ref):
            raise ApiError(
                422,
                "target_not_found",
                f"El destino «{ref}» ({_KIND_ES[kind]}) no existe en el modelo vigente",
                {"target_kind": kind, "target_ref": ref},
            )

    def _exists(self, model: SemanticModel, kind: str, ref: str) -> bool:
        if kind == "table":
            return ref in self.tables
        if kind == "column":
            table, _, column = ref.partition(".")
            return column in self.tables.get(table, set())
        parts = ref.split("->")
        if len(parts) != 2:
            return False
        return any(f"{r.from_}->{r.to}" == ref for r in model.relationships)

    def validate_tables(self, names: list[str]) -> None:
        missing = [n for n in dict.fromkeys(names) if not self.visible_table(n)]
        if missing:
            raise ApiError(
                422,
                "tables_not_found",
                f"Las tablas no existen en el modelo vigente: {', '.join(missing)}",
                {"tables": missing},
            )


_KIND_ES = {"table": "tabla", "column": "columna", "relationship": "relación"}


def _diagram_out(row: Diagram, ctx: _Ctx) -> DiagramOut:
    shown = [t for t in row.tables if t not in ctx.hidden]
    layout = Layout.model_validate(row.layout or {})
    layout.positions = {k: v for k, v in layout.positions.items() if k not in ctx.hidden}
    return DiagramOut(
        id=row.id,
        datasource_id=row.datasource_id,
        name=row.name,
        tables=shown,
        layout=layout,
        created_by=row.created_by,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _diagram_or_404(session: Session, datasource_id: uuid.UUID, diagram_id: uuid.UUID) -> Diagram:
    row = session.get(Diagram, diagram_id)
    if row is None or row.datasource_id != datasource_id:
        raise ApiError(404, "diagram_not_found", "El diagrama no existe")
    return row


def _own_or_admin(user: User, created_by: uuid.UUID | None) -> None:
    if not user.is_admin and created_by != user.id:
        raise ApiError(403, "forbidden", "Solo su autor o un administrador puede cambiarlo")


@router.get("/diagrams", response_model=list[DiagramOut])
def list_diagrams(datasource_id: uuid.UUID, session: SessionDep, user: UserDep) -> list[DiagramOut]:
    ctx = _Ctx(session, user, datasource_id)
    rows = session.scalars(
        select(Diagram).where(Diagram.datasource_id == datasource_id).order_by(Diagram.created_at)
    )
    return [_diagram_out(r, ctx) for r in rows]


@router.post("/diagrams", response_model=DiagramOut, status_code=201)
def create_diagram(
    datasource_id: uuid.UUID, body: DiagramCreate, session: SessionDep, user: UserDep
) -> DiagramOut:
    ctx = _Ctx(session, user, datasource_id)
    ctx.validate_tables(body.tables)
    row = Diagram(
        datasource_id=datasource_id,
        name=body.name,
        tables=list(dict.fromkeys(body.tables)),
        layout=(body.layout or Layout()).model_dump(),
        created_by=user.id,
    )
    row.updated_at = row.created_at = _now()
    session.add(row)
    session.commit()
    return _diagram_out(row, ctx)


@router.get("/diagrams/{diagram_id}", response_model=DiagramOut)
def get_diagram(
    datasource_id: uuid.UUID, diagram_id: uuid.UUID, session: SessionDep, user: UserDep
) -> DiagramOut:
    ctx = _Ctx(session, user, datasource_id)
    return _diagram_out(_diagram_or_404(session, datasource_id, diagram_id), ctx)


@router.patch("/diagrams/{diagram_id}", response_model=DiagramOut)
def update_diagram(
    datasource_id: uuid.UUID,
    diagram_id: uuid.UUID,
    body: DiagramUpdate,
    session: SessionDep,
    user: UserDep,
) -> DiagramOut:
    ctx = _Ctx(session, user, datasource_id)
    row = _diagram_or_404(session, datasource_id, diagram_id)
    _own_or_admin(user, row.created_by)
    if body.name is not None:
        row.name = body.name
    if body.tables is not None:
        ctx.validate_tables(body.tables)
        row.tables = list(dict.fromkeys(body.tables))
    if body.layout is not None:
        # Conserva las posiciones de tablas ocultas que este usuario no ve ni puede tocar.
        previous = Layout.model_validate(row.layout or {})
        merged = {k: v for k, v in previous.positions.items() if k in ctx.hidden}
        body.layout.positions = {**body.layout.positions, **merged}
        row.layout = body.layout.model_dump()
    row.updated_at = _now()
    session.commit()
    return _diagram_out(row, ctx)


@router.delete("/diagrams/{diagram_id}", status_code=204)
def delete_diagram(
    datasource_id: uuid.UUID, diagram_id: uuid.UUID, session: SessionDep, user: UserDep
) -> Response:
    _Ctx(session, user, datasource_id)
    row = _diagram_or_404(session, datasource_id, diagram_id)
    _own_or_admin(user, row.created_by)
    session.delete(row)
    session.commit()
    return Response(status_code=204)


def _note_out(row: ModelNote) -> NoteOut:
    return NoteOut.model_validate(row, from_attributes=True)


def _note_or_404(session: Session, datasource_id: uuid.UUID, note_id: uuid.UUID) -> ModelNote:
    row = session.get(ModelNote, note_id)
    if row is None or row.datasource_id != datasource_id:
        raise ApiError(404, "note_not_found", "La nota no existe")
    return row


@router.get("/notes", response_model=list[NoteOut])
def list_notes(
    datasource_id: uuid.UUID,
    session: SessionDep,
    user: UserDep,
    target_kind: TargetKind | None = None,
    target_ref: str | None = None,
) -> list[NoteOut]:
    ctx = _Ctx(session, user, datasource_id)
    query = select(ModelNote).where(ModelNote.datasource_id == datasource_id)
    if target_kind:
        query = query.where(ModelNote.target_kind == target_kind)
    if target_ref:
        query = query.where(ModelNote.target_ref == target_ref)
    rows = session.scalars(query.order_by(ModelNote.created_at))
    return [_note_out(r) for r in rows if ctx.target_visible(r.target_kind, r.target_ref)]


@router.post("/notes", response_model=NoteOut, status_code=201, dependencies=EDITOR)
def create_note(
    datasource_id: uuid.UUID, body: NoteCreate, session: SessionDep, user: UserDep
) -> NoteOut:
    ctx = _Ctx(session, user, datasource_id)
    ctx.validate_target(body.target_kind, body.target_ref)
    row = ModelNote(
        datasource_id=datasource_id,
        target_kind=body.target_kind,
        target_ref=body.target_ref,
        text=body.text,
        created_by=user.id,
    )
    row.updated_at = row.created_at = _now()
    session.add(row)
    session.commit()
    return _note_out(row)


@router.get("/notes/{note_id}", response_model=NoteOut)
def get_note(
    datasource_id: uuid.UUID, note_id: uuid.UUID, session: SessionDep, user: UserDep
) -> NoteOut:
    ctx = _Ctx(session, user, datasource_id)
    row = _note_or_404(session, datasource_id, note_id)
    if not ctx.target_visible(row.target_kind, row.target_ref):
        raise ApiError(404, "note_not_found", "La nota no existe")
    return _note_out(row)


@router.patch("/notes/{note_id}", response_model=NoteOut, dependencies=EDITOR)
def update_note(
    datasource_id: uuid.UUID,
    note_id: uuid.UUID,
    body: NoteUpdate,
    session: SessionDep,
    user: UserDep,
) -> NoteOut:
    _Ctx(session, user, datasource_id)
    row = _note_or_404(session, datasource_id, note_id)
    row.text = body.text
    row.updated_at = _now()
    session.commit()
    return _note_out(row)


@router.delete("/notes/{note_id}", status_code=204, dependencies=EDITOR)
def delete_note(
    datasource_id: uuid.UUID, note_id: uuid.UUID, session: SessionDep, user: UserDep
) -> Response:
    _Ctx(session, user, datasource_id)
    session.delete(_note_or_404(session, datasource_id, note_id))
    session.commit()
    return Response(status_code=204)


_COMMENT_FIELDS = CommentOut.model_fields.keys() - {"author"}


def _threads(
    session: Session, roots: list[ModelComment], replies: list[ModelComment]
) -> list[ThreadOut]:
    ids = {r.created_by for r in (*roots, *replies) if r.created_by}
    found = session.execute(select(User.id, User.email).where(User.id.in_(ids))) if ids else ()
    emails: dict[uuid.UUID | None, str] = {user_id: email for user_id, email in found}

    def out(row: ModelComment) -> dict[str, Any]:
        fields = {name: getattr(row, name) for name in _COMMENT_FIELDS}
        return {**fields, "author": emails.get(row.created_by)}

    return [
        ThreadOut(
            **out(root), replies=[CommentOut(**out(r)) for r in replies if r.parent_id == root.id]
        )
        for root in roots
    ]


def _root_or_404(session: Session, datasource_id: uuid.UUID, comment_id: uuid.UUID) -> ModelComment:
    row = session.get(ModelComment, comment_id)
    if row is None or row.datasource_id != datasource_id or row.parent_id is not None:
        raise ApiError(404, "comment_not_found", "El comentario no existe")
    return row


def _visible_root(
    session: Session, ctx: _Ctx, datasource_id: uuid.UUID, cid: uuid.UUID
) -> ModelComment:
    row = _root_or_404(session, datasource_id, cid)
    if not ctx.target_visible(row.target_kind, row.target_ref):
        raise ApiError(404, "comment_not_found", "El comentario no existe")
    return row


def _replies(session: Session, root_ids: list[uuid.UUID]) -> list[ModelComment]:
    if not root_ids:
        return []
    return list(
        session.scalars(
            select(ModelComment)
            .where(ModelComment.parent_id.in_(root_ids))
            .order_by(ModelComment.created_at)
        )
    )


@router.get("/comments", response_model=list[ThreadOut])
def list_comments(
    datasource_id: uuid.UUID,
    session: SessionDep,
    user: UserDep,
    target_kind: TargetKind | None = None,
    target_ref: str | None = None,
    resolved: bool | None = None,
) -> list[ThreadOut]:
    ctx = _Ctx(session, user, datasource_id)
    query = select(ModelComment).where(
        ModelComment.datasource_id == datasource_id, ModelComment.parent_id.is_(None)
    )
    if target_kind:
        query = query.where(ModelComment.target_kind == target_kind)
    if target_ref:
        query = query.where(ModelComment.target_ref == target_ref)
    if resolved is not None:
        query = query.where(ModelComment.resolved == resolved)
    roots = [
        r
        for r in session.scalars(query.order_by(ModelComment.created_at))
        if ctx.target_visible(r.target_kind, r.target_ref)
    ]
    return _threads(session, roots, _replies(session, [r.id for r in roots]))


@router.post("/comments", response_model=ThreadOut, status_code=201)
def create_comment(
    datasource_id: uuid.UUID, body: CommentCreate, session: SessionDep, user: UserDep
) -> ThreadOut:
    ctx = _Ctx(session, user, datasource_id)
    ctx.validate_target(body.target_kind, body.target_ref)
    row = ModelComment(
        datasource_id=datasource_id,
        target_kind=body.target_kind,
        target_ref=body.target_ref,
        text=body.text,
        created_by=user.id,
        created_at=_now(),
    )
    session.add(row)
    session.commit()
    return _threads(session, [row], [])[0]


@router.get("/comments/{comment_id}", response_model=ThreadOut)
def get_comment(
    datasource_id: uuid.UUID, comment_id: uuid.UUID, session: SessionDep, user: UserDep
) -> ThreadOut:
    ctx = _Ctx(session, user, datasource_id)
    root = _visible_root(session, ctx, datasource_id, comment_id)
    return _threads(session, [root], _replies(session, [root.id]))[0]


@router.post("/comments/{comment_id}/replies", response_model=ThreadOut, status_code=201)
def reply_comment(
    datasource_id: uuid.UUID,
    comment_id: uuid.UUID,
    body: ReplyCreate,
    session: SessionDep,
    user: UserDep,
) -> ThreadOut:
    ctx = _Ctx(session, user, datasource_id)
    root = _visible_root(session, ctx, datasource_id, comment_id)
    session.add(
        ModelComment(
            datasource_id=datasource_id,
            target_kind=root.target_kind,
            target_ref=root.target_ref,
            parent_id=root.id,
            text=body.text,
            created_by=user.id,
            created_at=_now(),
        )
    )
    session.commit()
    return _threads(session, [root], _replies(session, [root.id]))[0]


def _set_resolved(
    session: Session, user: User, datasource_id: uuid.UUID, comment_id: uuid.UUID, value: bool
) -> ThreadOut:
    ctx = _Ctx(session, user, datasource_id)
    root = _visible_root(session, ctx, datasource_id, comment_id)
    root.resolved = value
    root.resolved_by = user.id if value else None
    root.resolved_at = _now() if value else None
    session.commit()
    return _threads(session, [root], _replies(session, [root.id]))[0]


@router.post("/comments/{comment_id}/resolve", response_model=ThreadOut)
def resolve_comment(
    datasource_id: uuid.UUID, comment_id: uuid.UUID, session: SessionDep, user: UserDep
) -> ThreadOut:
    return _set_resolved(session, user, datasource_id, comment_id, True)


@router.post("/comments/{comment_id}/reopen", response_model=ThreadOut)
def reopen_comment(
    datasource_id: uuid.UUID, comment_id: uuid.UUID, session: SessionDep, user: UserDep
) -> ThreadOut:
    return _set_resolved(session, user, datasource_id, comment_id, False)
