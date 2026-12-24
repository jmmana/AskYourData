"""Una base que la app nunca ha visto, con el modelo automático y sin nada escrito a mano.

Tablas en inglés y preguntas en español: nada de lo que se prueba aquí depende de las demos.
"""

import json
import sqlite3
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.agent.events import Event
from app.agent.orchestrator import Orchestrator
from app.db.models import Base, Conversation, Datasource
from app.db.session import make_engine
from app.engine.executor import QueryExecutor
from app.engine.guard import GuardCache
from app.llm.gateway import Gateway, ProviderConfig
from app.semantic.auto import build_model

NOW = datetime(2026, 11, 25, 15, 30, tzinfo=UTC)
SCHEMA = """
CREATE TABLE owner (owner_id INTEGER PRIMARY KEY, full_name TEXT, town TEXT);
CREATE TABLE species (code TEXT PRIMARY KEY, label TEXT);
CREATE TABLE pet (pet_id INTEGER PRIMARY KEY, owner_id INTEGER REFERENCES owner(owner_id),
  species_code TEXT REFERENCES species(code));
CREATE TABLE staff (staff_id INTEGER PRIMARY KEY, full_name TEXT, job_title TEXT,
  reports_to INTEGER REFERENCES staff(staff_id));
CREATE TABLE visit (visit_id INTEGER PRIMARY KEY, pet_id INTEGER REFERENCES pet(pet_id),
  staff_id INTEGER REFERENCES staff(staff_id), visited_at DATETIME, status TEXT);
INSERT INTO owner VALUES (1, 'Ann', 'York'), (2, 'Bob', 'Leeds');
INSERT INTO species VALUES ('CAN', 'Dog'), ('FEL', 'Cat');
INSERT INTO pet VALUES (1, 1, 'CAN'), (2, 2, 'CAN'), (3, 2, 'FEL');
INSERT INTO staff VALUES (1, 'Liz', 'Area lead', NULL), (2, 'Max', 'Area lead', NULL),
  (3, 'Joe', 'Vet', 1), (4, 'Kim', 'Vet', 2);
INSERT INTO visit VALUES (1, 1, 3, '2025-03-01 09:00:00', 'done'),
  (2, 2, 3, '2025-12-31 18:30:00', 'NO_SHOW'), (3, 3, 4, '2025-06-01 10:00:00', 'done');
"""

Ask = Callable[..., list[list[Event]]]


@pytest.fixture
def ask(tmp_path: Path) -> Iterator[Ask]:
    """Hace las preguntas en una misma conversación, con las respuestas dadas de la IA."""
    path = tmp_path / "clinic.db"
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
    url = f"sqlite:///{path}"
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    executor = QueryExecutor()
    with Session(engine, expire_on_commit=False) as session:
        source = Datasource(
            name="clinic", dialect="sqlite", url_encrypted=b"x", execute=True, privacy="schema"
        )
        session.add(source)
        session.commit()
        conversation = Conversation(datasource_id=source.id)
        session.add(conversation)
        session.commit()
        model = build_model(source, url)

        def run(questions: list[str], *replies: dict[str, Any] | str) -> list[list[Event]]:
            texts = [r if isinstance(r, str) else json.dumps(r) for r in replies]
            gateway = Gateway(ProviderConfig("fake", "fake-1", {"responses": texts}))
            return [
                list(
                    Orchestrator(
                        session,
                        gateway,
                        source,
                        model,
                        1,
                        url,
                        query_executor=executor,
                        guard_cache=GuardCache(),
                        now=NOW,
                    ).run(conversation, question)
                )
                for question in questions
            ]

        yield run
    executor.dispose()
    engine.dispose()


def _sql(text: str) -> dict[str, Any]:
    return {"intent": "sql", "sql": text}


def _rows(events: list[Event]) -> list[list[Any]]:
    return next(e.payload()["rows"] for e in events if e.type == "result")


DOGS = (
    "SELECT COUNT(*) FROM pet JOIN species s ON s.code = pet.species_code WHERE s.label = 'perro'"
)


def test_un_valor_en_otro_idioma_se_traduce_y_se_avisa(ask: Ask) -> None:
    (events,) = ask(["¿Cuántos perros hay?"], _sql(DOGS), "dog\ncanine\ncan", "Hay 2.")
    assert _rows(events) == [[2]]
    answer = next(e.payload()["text"] for e in events if e.type == "answer")
    assert "Tomé «perro» como «Dog»" in answer


def test_si_nada_coincide_pregunta_con_los_valores_reales_y_retoma(ask: Ask) -> None:
    first, second = ask(["¿Cuántos perros hay?", "Dog"], _sql(DOGS), "can", "Hay 2.")
    asked = next(e.payload() for e in first if e.type == "clarification")
    assert asked["options"] == ["Cat", "Dog"]
    assert "Dog" not in asked["question"]  # ese texto pasa al historial que ve la IA
    assert not any(e.type == "result" for e in first)
    assert _rows(second) == [[2]]


def test_un_valor_de_otra_columna_se_repara(ask: Ask) -> None:
    wrong = (
        "SELECT COUNT(*) FROM pet JOIN species s ON s.code = pet.species_code "
        "WHERE s.label = 'York'"
    )
    right = (
        "SELECT COUNT(*) FROM pet JOIN owner o ON o.owner_id = pet.owner_id WHERE o.town = 'York'"
    )
    (events,) = ask(["¿Cuántas mascotas son de York?"], _sql(wrong), right, "Una.")
    assert _rows(events) == [[1]]


@pytest.mark.parametrize("condition", ["status = 'No Show'", "status LIKE '%no-shów%'"])
def test_espacios_signos_y_tildes_no_gastan_ia(ask: Ask, condition: str) -> None:
    sql = f"SELECT COUNT(*) FROM visit WHERE {condition}"
    (events,) = ask(["¿Cuántas visitas no show hubo?"], _sql(sql), "Una.")
    assert _rows(events) == [[1]]


def test_el_ultimo_dia_cuenta_completo_si_la_columna_tiene_hora(ask: Ask) -> None:
    sql = "SELECT COUNT(*) FROM visit WHERE visited_at BETWEEN '2025-01-01' AND '2025-12-31'"
    (events,) = ask(["¿Cuántas visitas hubo en 2025?"], _sql(sql), "Tres.")
    assert _rows(events) == [[3]]


@pytest.mark.parametrize(
    "total",
    [
        "SELECT s.job_title, COUNT(*) FROM visit v JOIN staff s ON s.staff_id = v.staff_id "
        "GROUP BY s.job_title",
        "SELECT v.* FROM visit v JOIN staff s ON s.staff_id = v.staff_id",
    ],
)
def test_un_nivel_de_la_jerarquia_da_una_fila_por_jefe(ask: Ask, total: str) -> None:
    by_name = (
        "SELECT s.full_name, COUNT(*) FROM visit v JOIN staff s ON s.staff_id = v.staff_id "
        "GROUP BY s.full_name"
    )
    (events,) = ask(["Visitas por area lead"], _sql(total), by_name, "Listo.")
    assert sorted(_rows(events)) == [["Liz", 2], ["Max", 1]]
