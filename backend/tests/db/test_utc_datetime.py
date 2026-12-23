"""Las fechas de la app salen siempre en UTC y con zona, también con SQLite."""

from datetime import UTC, datetime, timedelta, timezone

from sqlalchemy import Column, DateTime, Integer, MetaData, Table, create_engine, func, select

from app.db.models import Base, UtcDateTime


def test_las_fechas_vuelven_con_zona_y_en_utc() -> None:
    table = Table(
        "t", MetaData(), Column("id", Integer, primary_key=True), Column("at", UtcDateTime)
    )
    colombia = timezone(timedelta(hours=-5))
    expected = datetime(2026, 12, 23, 3, 6, tzinfo=UTC)
    engine = create_engine("sqlite://")
    with engine.begin() as connection:
        table.create(connection)
        moments = [expected.astimezone(colombia), expected.replace(tzinfo=None), None]
        connection.execute(table.insert(), [{"at": moment} for moment in moments])
        saved = connection.scalars(select(table.c.at).order_by(table.c.id)).all()
        assert saved == [expected, expected, None]
        assert saved[0].isoformat() == "2026-12-23T03:06:00+00:00"
        # Se compara el instante, venga en la zona que venga.
        before = datetime(2026, 12, 22, 22, 0, tzinfo=colombia)
        count = select(func.count()).select_from(table).where(table.c.at > before)
        assert connection.scalar(count) == 2


def test_ninguna_columna_guarda_fechas_sin_zona() -> None:
    columns = [c for t in Base.metadata.tables.values() for c in t.columns]
    assert [str(c) for c in columns if isinstance(c.type, DateTime)] == []
