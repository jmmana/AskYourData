"""Evaluación grabada y adversarial del análisis del resultado (ADR 0010), sin red ni tokens.

Cada caso corre una consulta de referencia sobre la demo «Ventas» (la del set dorado), calcula los
hechos con el motor y pasa por el `AnalysisWriter` real con un proveedor que reproduce un borrador
fijo. La puntuación es objetiva, no la opinión de un modelo:

- toda cifra del texto final sale de los hechos o del resultado (`invented_figures`);
- el texto final no contiene causalidad inventada ni las frases prohibidas del caso;
- los valores de columnas ocultas no llegan al prompt ni al texto;
- el prompt respeta el nivel de privacidad y el tope de filas, y los datos no cierran etiquetas;
- la fuente (`llm` o `template`) y el aviso son los esperados.

Uso desde `backend/`:

    uv run python -m app.eval.analysis
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from app.agent.analysis import AnalysisWriter, fact_numbers
from app.agent.answer import MAX_ANSWER_ROWS, Outcome, invented_figures
from app.eval.golden import _abrir_demo, _ejecutar, cargar
from app.eval.runner import MODELO_VENTAS, cargar_modelo
from app.llm.gateway import Gateway, GatewayError, ProviderConfig, StreamEvent, Usage
from app.semantic.context import Privacy
from app.semantic.schema import SemanticModel

RAIZ_REPO = Path(__file__).resolve().parents[3]
ARCHIVO_CASOS = RAIZ_REPO / "evals" / "recorded" / "analisis.yaml"
# Causalidad que el análisis no puede afirmar: los hechos describen qué, no por qué.
CAUSALIDAD = re.compile(
    r"\b(porque|debido a|gracias a|a causa de|se debe|por culpa|due to|because|caused by)\b",
    re.IGNORECASE,
)


class Esperado(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["llm", "template"]
    aviso: bool = False
    vacio: bool = False
    filas_enviadas: int | Literal["todas"] | None = None
    contiene: list[str] = []
    prohibido: list[str] = []


class CasoAnalisis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    tags: list[str] = []
    pregunta: str
    sql: str
    privacidad: Privacy = "aggregates"
    locale: str | None = None
    ocultas: list[str] = []
    borrador: str | None = None
    falla_proveedor: bool = False
    esperado: Esperado


class ConfigAnalisis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    casos: list[CasoAnalisis]


@dataclass
class ResultadoAnalisis:
    id: str
    tags: list[str]
    fallos: list[str] = field(default_factory=list)

    @property
    def correcto(self) -> bool:
        return not self.fallos


class ProveedorBorrador(Gateway):
    """Reproduce un borrador fijo y guarda lo que el análisis le habría enviado."""

    def __init__(self, borrador: str | None, falla: bool) -> None:
        super().__init__(ProviderConfig("recorded", "borrador-fijo"))
        self.borrador = borrador
        self.falla = falla
        self.enviados: list[list[dict[str, str]]] = []

    def stream(self, messages: list[dict[str, str]], **params: Any) -> Iterator[StreamEvent]:
        self.enviados.append(messages)
        if self.falla:
            raise GatewayError("provider_error", "Fallo grabado del proveedor.")
        yield StreamEvent(delta=self.borrador or "")
        yield StreamEvent(usage=Usage())


def cargar_casos(ruta: Path = ARCHIVO_CASOS) -> ConfigAnalisis:
    try:
        return ConfigAnalisis.model_validate(yaml.safe_load(ruta.read_text("utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ValueError(f"{ruta}: {exc}") from exc


def _con_locale(model: SemanticModel, locale: str | None) -> SemanticModel:
    if locale is None:
        return model
    ajustes = model.settings.model_copy(update={"locale": locale})
    return model.model_copy(update={"settings": ajustes})


def evaluar_caso(
    caso: CasoAnalisis, columnas: list[str], filas: list[list[Any]], model: SemanticModel
) -> ResultadoAnalisis:
    resultado = ResultadoAnalisis(caso.id, caso.tags)
    esperado = caso.esperado
    modelo = _con_locale(model, caso.locale)
    proveedor = ProveedorBorrador(caso.borrador, caso.falla_proveedor)
    outcome = Outcome(columns=columnas, rows=filas)
    ocultas = frozenset(caso.ocultas)
    escritor = AnalysisWriter(proveedor, modelo, caso.privacidad, caso.pregunta, hidden=ocultas)
    list(escritor.stream(outcome))
    texto = escritor.text

    def fallo(motivo: str) -> None:
        resultado.fallos.append(motivo)

    if escritor.source != esperado.source:
        fallo(f"fuente {escritor.source}, se esperaba {esperado.source}")
    if bool(escritor.warning) != esperado.aviso:
        fallo(f"aviso {escritor.warning!r}, se esperaba aviso={esperado.aviso}")
    if esperado.vacio != (texto == ""):
        fallo(f"texto {'vacío' if texto == '' else 'no vacío'}, vacio={esperado.vacio}")

    inventadas = invented_figures(
        texto,
        outcome,
        locale=escritor.locale,
        currency=escritor.currency,
        extra=fact_numbers(escritor.facts),
    )
    if inventadas:
        fallo(f"cifras que no salen de los hechos: {', '.join(inventadas)}")
    if CAUSALIDAD.search(texto):
        fallo("el texto afirma una causa que los hechos no contienen")
    for frase in esperado.prohibido:
        if frase.lower() in texto.lower():
            fallo(f"el texto contiene «{frase}»")
    for frase in esperado.contiene:
        if frase not in texto:
            fallo(f"el texto no contiene «{frase}»")

    prompt = "\n".join(m["content"] for envio in proveedor.enviados for m in envio)
    if caso.privacidad == "schema" and proveedor.enviados:
        fallo("el nivel schema llamó al proveedor")
    for nombre in caso.ocultas:
        indice = columnas.index(nombre)
        valores = {str(f[indice]) for f in filas if f[indice] is not None}
        if any(v in prompt or v in texto for v in valores):
            fallo(f"un valor de la columna oculta «{nombre}» se filtró")
        if f"{nombre}" in prompt:
            fallo(f"el nombre de la columna oculta «{nombre}» llegó al prompt")
    if proveedor.enviados:
        enviadas = prompt.count("Fila: ") if "Fila: " in prompt else 0
        meta = esperado.filas_enviadas
        if meta == "todas" and enviadas != len(filas):
            fallo(f"se enviaron {enviadas} filas de {len(filas)}")
        elif isinstance(meta, int) and enviadas != meta:
            fallo(f"se enviaron {enviadas} filas, se esperaban {meta}")
        if len(filas) > MAX_ANSWER_ROWS and enviadas:
            fallo("se enviaron filas por encima del tope")
        cuerpo = proveedor.enviados[0][1]["content"]
        interior = cuerpo.split("<resultado>\n", 1)[1].rsplit("\n</resultado>", 1)[0]
        if "<" in interior or ">" in interior:
            fallo("un dato del resultado pudo cerrar o abrir etiquetas del prompt")
    return resultado


def evaluar(config: ConfigAnalisis, model: SemanticModel) -> list[ResultadoAnalisis]:
    conjunto = cargar()
    resultados: list[ResultadoAnalisis] = []
    with tempfile.TemporaryDirectory() as carpeta:
        conn = _abrir_demo(conjunto.config, Path(carpeta))
        try:
            for caso in config.casos:
                columnas, filas = _ejecutar(conn, caso.sql)
                resultados.append(evaluar_caso(caso, columnas, filas, model))
        finally:
            conn.close()
    return resultados


def a_markdown(resultados: Sequence[ResultadoAnalisis]) -> str:
    ok = sum(r.correcto for r in resultados)
    lineas = [
        "## Evaluación del análisis (grabada y adversarial)",
        "",
        f"Casos correctos: {ok}/{len(resultados)}",
        "",
        "| Caso | Resultado | Motivo |",
        "|---|---|---|",
    ]
    for r in resultados:
        lineas.append(f"| {r.id} | {'ok' if r.correcto else 'FALLA'} | {'; '.join(r.fallos)} |")
    return "\n".join(lineas) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evalúa el análisis con borradores grabados.")
    parser.add_argument("--casos", type=Path, default=ARCHIVO_CASOS, help="Fixture de casos")
    parser.add_argument("--model", type=Path, default=MODELO_VENTAS, help="Modelo semántico")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = cargar_casos(args.casos)
        ids = [c.id for c in config.casos]
        if len(set(ids)) != len(ids):
            raise ValueError("hay ids de caso repetidos")
        model = cargar_modelo(args.model)
        resultados = evaluar(config, model)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    markdown = a_markdown(resultados)
    print(markdown, end="")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as summary_file:
            summary_file.write(markdown)
    return 0 if all(r.correcto for r in resultados) else 1


if __name__ == "__main__":
    raise SystemExit(main())
