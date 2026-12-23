import importlib
import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.agent.clarify import ALL_OPTION, Pending, apply_reply
from app.agent.entities import (
    SEARCH_LIMIT,
    EntityQuestion,
    agreeing_values,
    like_pattern,
    resolve_filters,
    search_sql,
    single_entity_field,
)
from app.agent.events import Event
from app.agent.orchestrator import Orchestrator
from app.agent.plan import Plan
from app.db.models import Base, Conversation, Datasource
from app.db.session import make_engine
from app.demo.seed import generar
from app.engine.catalog import PlanFilter
from app.engine.executor import QueryExecutor
from app.engine.guard import GuardCache, check_sql
from app.engine.periods import PeriodConfig
from app.llm.gateway import Gateway, ProviderConfig
from app.semantic.schema import SemanticModel, parse_semantic_model

EXAMPLE = Path(__file__).parents[3] / "examples" / "ventas" / "semantic-model.yaml"
NOW = datetime(2026, 11, 25, 15, 30, tzinfo=UTC)
CONFIG = PeriodConfig(timezone="America/Bogota", week_starts_on="monday", locale="es-CO")
BOGOTA = ["Bogotá Andino", "Bogotá Titán", "Bogotá Unicentro"]


@pytest.fixture(scope="module")
def model() -> SemanticModel:
    yaml = importlib.import_module("yaml")
    return parse_semantic_model(yaml.safe_load(EXAMPLE.read_text()))


@pytest.fixture(scope="module")
def demo_url(tmp_path_factory: pytest.TempPathFactory) -> str:
    path = tmp_path_factory.mktemp("demo") / "ventas.db"
    generar(path, seed=42, hasta=date(2026, 11, 25))
    return f"sqlite:///{path}"


@pytest.fixture
def session(tmp_path: Path) -> Iterator[Session]:
    engine = make_engine(f"sqlite:///{tmp_path / 'app.db'}")
    Base.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as s:
        yield s
    engine.dispose()


@pytest.fixture
def query_executor() -> Iterator[QueryExecutor]:
    ex = QueryExecutor()
    yield ex
    ex.dispose()


@pytest.fixture
def datasource(session: Session) -> Datasource:
    source = Datasource(
        name="demo",
        dialect="sqlite",
        url_encrypted=b"no-se-usa",
        execute=True,
        privacy="aggregates",
    )
    session.add(source)
    session.commit()
    return source


@pytest.fixture
def runner(
    model: SemanticModel, datasource: Datasource, demo_url: str, query_executor: QueryExecutor
) -> Any:
    """Corre la búsqueda como el orquestador: guardián primero, luego el ejecutor."""
    cache = GuardCache()
    seen: list[str] = []

    def run(sql: str) -> list[str]:
        guarded = check_sql(sql, model, datasource, 1, "gerencia_general", cache=cache)
        assert guarded.allowed and guarded.sql is not None, guarded.violations
        seen.append(guarded.sql)
        result = query_executor.execute_sync(str(datasource.id), demo_url, "sqlite", guarded.sql)
        return [str(row[0]) for row in result.rows]

    run.seen = seen  # type: ignore[attr-defined]
    return run


# --------------------------------------------------------------------------- búsqueda


def test_el_patron_ignora_tildes_y_mayusculas() -> None:
    assert like_pattern("BOGOTÁ") == like_pattern("bogota") == "%b_g_t_%"
    assert like_pattern("100%_x'y") == "%100__x''y%"
    assert like_pattern("Peña") == "%p___%"
    assert search_sql("sucursales.nombre", "Bogotá").endswith("LIMIT 20")


@pytest.mark.parametrize("term", ["Bogotá", "bogota", "BOGOTA", "bogotá"])
def test_bogota_ofrece_las_tres_tiendas(model: SemanticModel, runner: Any, term: str) -> None:
    filters = [PlanFilter("sucursales.nombre", "contains", term)]
    with pytest.raises(EntityQuestion) as caught:
        resolve_filters(model, filters, runner)
    asked = caught.value.question
    assert asked.options == [*BOGOTA, ALL_OPTION]
    assert asked.slot == "entity:sucursales.nombre"
    assert "3 valores" in asked.question
    assert all("LIMIT 20" in sql for sql in runner.seen)


def test_una_coincidencia_se_usa(model: SemanticModel, runner: Any) -> None:
    filters = [PlanFilter("sucursales.nombre", "contains", "unicentro")]
    resolved = resolve_filters(model, filters, runner)
    assert resolved == (PlanFilter("sucursales.nombre", "=", "Bogotá Unicentro"),)
    city = resolve_filters(model, [PlanFilter("sucursales.ciudad", "=", "medellin")], runner)
    assert city == (PlanFilter("sucursales.ciudad", "=", "Medellín"),)


def test_igualdad_con_valor_exacto_no_pregunta(model: SemanticModel, runner: Any) -> None:
    resolved = resolve_filters(model, [PlanFilter("sucursales.ciudad", "=", "bogota")], runner)
    assert resolved == (PlanFilter("sucursales.ciudad", "=", "Bogotá"),)


def test_ninguna_coincidencia_muestra_valores_parecidos(model: SemanticModel, runner: Any) -> None:
    with pytest.raises(EntityQuestion) as caught:
        resolve_filters(model, [PlanFilter("sucursales.ciudad", "=", "Bogota DC")], runner)
    asked = caught.value.question
    assert "No encontré «Bogota DC»" in asked.question
    assert "Bogotá" in asked.options and ALL_OPTION not in asked.options

    with pytest.raises(EntityQuestion) as typo:
        resolve_filters(model, [PlanFilter("sucursales.ciudad", "=", "Medelin")], runner)
    assert "Medellín" in typo.value.question.options

    with pytest.raises(EntityQuestion) as nothing:
        resolve_filters(model, [PlanFilter("sucursales.ciudad", "=", "zzzzzz")], runner)
    assert nothing.value.question.options == []
    assert "No encontré «zzzzzz»" in nothing.value.question.question


def test_otros_filtros_pasan_sin_buscar(model: SemanticModel) -> None:
    def never(sql: str) -> list[str]:
        raise AssertionError(sql)

    filters = (
        PlanFilter("facturas.total", ">", 100),
        PlanFilter("sucursales.ciudad", "!=", "Cali"),
        PlanFilter("facturas.id", "in", [1, 2]),
    )
    assert resolve_filters(model, filters, never) == filters


def test_una_lista_con_nombres_incompletos_usa_los_reales(
    model: SemanticModel, runner: Any
) -> None:
    item = PlanFilter("sucursales.nombre", "in", ["Chipichape", "barranquilla buenavista"])

    (resolved,) = resolve_filters(model, [item], runner)

    assert resolved.value == ["Cali Chipichape", "Barranquilla Buenavista"]


def test_en_una_lista_solo_se_pregunta_por_el_texto_dudoso(
    model: SemanticModel, runner: Any
) -> None:
    item = PlanFilter("sucursales.nombre", "in", ["Chipichape", "Bogotá"])
    with pytest.raises(EntityQuestion) as caught:
        resolve_filters(model, [item], runner)
    asked = caught.value.question
    assert asked.options == [*BOGOTA, ALL_OPTION]

    plan = Plan.model_validate(
        {
            "intent": "metric",
            "metric": "ventas_netas",
            "filters": [{"field": item.field, "op": "in", "value": item.value}],
        }
    )
    pending = Pending(asked.slot, tuple(asked.options))
    one = apply_reply(plan, pending, "Bogotá Titán", model, CONFIG, NOW)
    every = apply_reply(plan, pending, "todas", model, CONFIG, NOW)

    assert one is not None and one.filters[0].value == ["Chipichape", "Bogotá Titán"]
    assert every is not None and every.filters[0].value == ["Chipichape", *BOGOTA]


def test_en_una_lista_un_texto_que_no_existe_se_pregunta(model: SemanticModel, runner: Any) -> None:
    item = PlanFilter("sucursales.ciudad", "in", ["Cali", "zzzzzz"])
    with pytest.raises(EntityQuestion, match="zzzzzz"):
        resolve_filters(model, [item], runner)


# --------------------------------------------------------------------------- respuesta


def test_la_respuesta_reemplaza_el_filtro(model: SemanticModel) -> None:
    plan = Plan.model_validate(
        {
            "intent": "metric",
            "metric": "ventas_netas",
            "filters": [{"field": "sucursales.nombre", "op": "contains", "value": "Bogotá"}],
        }
    )
    pending = Pending("entity:sucursales.nombre", [*BOGOTA, ALL_OPTION])
    one = apply_reply(plan, pending, "Bogotá Titán", model, CONFIG, NOW)
    assert one is not None
    assert [(f.op, f.value) for f in one.filters] == [("=", "Bogotá Titán")]
    typed = apply_reply(plan, pending, "bogota unicentro", model, CONFIG, NOW)
    assert typed is not None and typed.filters[0].value == "Bogotá Unicentro"
    every = apply_reply(plan, pending, "todas", model, CONFIG, NOW)
    assert every is not None
    assert (every.filters[0].op, every.filters[0].value) == ("in", BOGOTA)
    assert apply_reply(plan, pending, "ninguna de esas", model, CONFIG, NOW) is None


# --------------------------------------------------------------------------- punta a punta


def _orchestrator(
    session: Session,
    model: SemanticModel,
    datasource: Datasource,
    demo_url: str,
    query_executor: QueryExecutor,
    answers: list[dict[str, Any] | str],
) -> tuple[Orchestrator, Conversation]:
    texts = [a if isinstance(a, str) else json.dumps(a) for a in answers]
    gateway = Gateway(ProviderConfig("fake", "fake-1", {"responses": texts}))
    conversation = Conversation(datasource_id=datasource.id)
    session.add(conversation)
    session.commit()
    orchestrator = Orchestrator(
        session,
        gateway,
        datasource,
        model,
        1,
        demo_url,
        role="gerencia_general",
        query_executor=query_executor,
        guard_cache=GuardCache(),
        now=NOW,
    )
    return orchestrator, conversation


def test_ventas_en_bogota_pregunta_y_la_respuesta_retoma(
    session: Session,
    model: SemanticModel,
    datasource: Datasource,
    demo_url: str,
    query_executor: QueryExecutor,
) -> None:
    plan = {
        "intent": "metric",
        "metric": "ventas_netas",
        "period_text": "este mes",
        "filters": [{"field": "sucursales.nombre", "op": "contains", "value": "Bogotá"}],
    }
    orchestrator, conversation = _orchestrator(
        session, model, datasource, demo_url, query_executor, [plan, "Listo."]
    )

    first: list[Event] = list(orchestrator.run(conversation, "ventas en Bogotá este mes"))
    asked = [e.payload() for e in first if e.type == "clarification"][0]
    assert asked["options"] == [*BOGOTA, ALL_OPTION]
    assert "sql" not in [e.type for e in first]

    second = list(orchestrator.run(conversation, "Todas"))
    types = [e.type for e in second]
    assert "error" not in types and "clarification" not in types and "result" in types
    sql = [e.payload() for e in second if e.type == "sql"][0]["sql"]
    assert all(name in sql for name in BOGOTA)


def test_un_valor_en_la_columna_equivocada_pasa_a_la_que_lo_tiene(
    model: SemanticModel, runner: Any
) -> None:
    """«mayoristas» es un canal, no un segmento de cliente."""
    wrong = [PlanFilter("clientes.segmento", "=", "mayoristas")]
    dimensions = next(m for m in model.metrics if m.name == "ventas_netas").dimensions
    assert resolve_filters(model, wrong, runner, dimensions) == (
        PlanFilter("facturas.canal", "=", "MAYORISTA"),
    )
    # Sin otras columnas donde buscar, o si ninguna lo tiene, se pregunta como siempre.
    for value, others in (("mayoristas", []), ("gubernamental", dimensions)):
        with pytest.raises(EntityQuestion):
            resolve_filters(model, [PlanFilter("clientes.segmento", "=", value)], runner, others)


def test_el_plural_encuentra_el_valor_en_su_columna(model: SemanticModel, runner: Any) -> None:
    plural = [PlanFilter("clientes.segmento", "=", "empresas")]
    assert resolve_filters(model, plural, runner) == (
        PlanFilter("clientes.segmento", "=", "EMPRESA"),
    )


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Ventas de la tienda de Bogotá el mes pasado", "sucursales.nombre"),
        ("Sales of the Bogotá store last month", "sucursales.nombre"),
        ("¿Cuánto vendió la sede Bogota?", "sucursales.nombre"),
        ("Ventas del mes pasado en Bogotá", None),
        ("Ventas de las tiendas de Bogotá", None),
        ("Ventas por tienda de Bogotá", None),
    ],
)
def test_un_solo_local_o_toda_la_ciudad(
    model: SemanticModel, runner: Any, question: str, expected: str | None
) -> None:
    city = PlanFilter("sucursales.ciudad", "=", "Bogotá")
    others = ["sucursales.nombre", "sucursales.region", "facturas.canal"]
    assert single_entity_field(model, city, question, others, runner) == expected


def test_la_tienda_de_una_ciudad_pregunta_aunque_la_ia_filtre_por_ciudad(
    session: Session,
    model: SemanticModel,
    datasource: Datasource,
    demo_url: str,
    query_executor: QueryExecutor,
) -> None:
    plan = {
        "intent": "metric",
        "metric": "ventas_netas",
        "period_text": "este mes",
        "filters": [{"field": "sucursales.ciudad", "op": "=", "value": "Bogotá"}],
    }
    orchestrator, conversation = _orchestrator(
        session, model, datasource, demo_url, query_executor, [plan, "Listo."]
    )

    first = list(orchestrator.run(conversation, "Ventas de la tienda de Bogotá este mes"))
    assert [e.payload() for e in first if e.type == "clarification"][0]["options"] == [
        *BOGOTA,
        ALL_OPTION,
    ]
    second = list(orchestrator.run(conversation, "Bogotá Titán"))
    sql = [e.payload() for e in second if e.type == "sql"][0]["sql"]
    assert "Bogotá Titán" in sql and "ciudad" not in sql


@pytest.mark.parametrize("op", ["=", "contains"])
def test_la_tienda_de_una_ciudad_pregunta_si_la_ia_ya_filtro_por_tienda(
    session: Session,
    model: SemanticModel,
    datasource: Datasource,
    demo_url: str,
    query_executor: QueryExecutor,
    op: str,
) -> None:
    plan = {
        "intent": "metric",
        "metric": "ventas_netas",
        "period_text": "este mes",
        "filters": [{"field": "sucursales.nombre", "op": op, "value": "Bogotá"}],
    }
    orchestrator, conversation = _orchestrator(
        session, model, datasource, demo_url, query_executor, [plan, "Listo."]
    )

    first = list(orchestrator.run(conversation, "Ventas de la tienda de Bogotá este mes"))
    second = list(orchestrator.run(conversation, "Bogotá Titán"))

    assert "clarification" in [e.type for e in first]
    assert "result" in [e.type for e in second]


def test_ciudad_y_tienda_a_la_vez_no_vuelven_a_preguntar(
    session: Session, datasource: Datasource, tmp_path: Path, query_executor: QueryExecutor
) -> None:
    """En omnicanal la ciudad es otra tabla: los dos filtros acababan siendo el mismo."""
    yaml = importlib.import_module("yaml")
    seed = importlib.import_module("app.demo.omnicanal_seed")
    path = EXAMPLE.parents[1] / "omnicanal" / "semantic-model.yaml"
    omni = parse_semantic_model(yaml.safe_load(path.read_text()))
    base = tmp_path / "omnicanal.db"
    seed.generar(base, seed=42, hasta=date(2026, 11, 25), facturas=1500)
    plan = {
        "intent": "metric",
        "metric": "ventas_netas",
        "period_text": "este año",
        "filters": [
            {"field": "ciudades.nombre", "op": "=", "value": "Medellín"},
            {"field": "sucursales.nombre", "op": "contains", "value": "Medellín"},
        ],
    }
    orchestrator, conversation = _orchestrator(
        session, omni, datasource, f"sqlite:///{base}", query_executor, [plan, "Listo."]
    )
    orchestrator.role = omni.security.default_role

    first = list(orchestrator.run(conversation, "Ventas de la tienda de Medellín este año"))
    second = list(orchestrator.run(conversation, "Medellín Tienda 1"))

    assert "clarification" in [e.type for e in first]
    assert "clarification" not in [e.type for e in second]
    assert "result" in [e.type for e in second]


def test_un_solo_local_con_el_nombre_de_la_tabla() -> None:
    """En omnicanal «tiendas» es sinónimo de la tabla, no de la columna, y la ciudad va aparte."""
    yaml = importlib.import_module("yaml")
    path = EXAMPLE.parents[1] / "omnicanal" / "semantic-model.yaml"
    omni = parse_semantic_model(yaml.safe_load(path.read_text()))
    city = PlanFilter("ciudades.nombre", "=", "Medellín")
    others = ["sucursales.nombre", "sucursales.tipo", "regiones.nombre", "ciudades.nombre"]

    def run(sql: str) -> list[Any]:
        return ["Medellín Centro", "Medellín Sur"] if "sucursales" in sql else []

    def field(question: str) -> str | None:
        return single_entity_field(omni, city, question, others, run)

    assert field("Ventas de la tienda de Medellín el mes pasado") == "sucursales.nombre"
    assert field("Ventas en Medellín el mes pasado") is None


@pytest.mark.parametrize("term", ["línea", "en línea", "Internet", "web"])
def test_en_linea_es_el_canal_online(term: str) -> None:
    channels = ["MAYORISTA", "ONLINE", "TIENDA"]
    assert agreeing_values("facturas.canal", term, lambda _: channels) == ["ONLINE"]
    assert agreeing_values("facturas.canal", term, lambda _: ["TIENDA"]) == []
    assert agreeing_values("productos.nombre", term, lambda _: ["ONLINE"] * SEARCH_LIMIT) == []
