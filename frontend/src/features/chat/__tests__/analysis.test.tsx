import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { I18nProvider } from "@/lib/i18n";
import { Exchange } from "../Exchange";
import { messagesFromStored, turnFromEvents } from "../rebuild";
import type { TurnEvent } from "../types";
import { initialTurnState, turnReducer, type TurnAction } from "../turnReducer";

const base: TurnEvent[] = [
  { type: "turn.started", data: { turn_id: "t1", conversation_id: "c1" } },
  { type: "answer", data: { text: "Vendiste 25." } },
];
const completed: TurnEvent = {
  type: "turn.completed",
  data: { usage: { tokens_in: 0, tokens_out: 0, cost_usd: 0 }, elapsed_ms: 1 },
};

function run(events: TurnAction[]) {
  return events.reduce(turnReducer, initialTurnState);
}

function view(events: TurnAction[]) {
  return render(
    <I18nProvider>
      <Exchange question="¿Cuánto?" turn={run(events)} format={{ metricLabels: {} }} />
    </I18nProvider>,
  );
}

describe("reducer del análisis", () => {
  it("acumula deltas y el evento final los reemplaza", () => {
    const s = run([
      ...base,
      { type: "analysis.delta", data: { text: "Subió " } },
      { type: "analysis.delta", data: { text: "12 %" } },
    ]);
    expect(s.analysis).toBe("Subió 12 %");
    expect(s.analysisFinal).toBe(false);
    const done = turnReducer(s, {
      type: "analysis",
      data: { text: "Plantilla", source: "template" },
    });
    expect(done).toMatchObject({
      analysis: "Plantilla",
      analysisFinal: true,
      analysisSource: "template",
    });
    const late = turnReducer(done, { type: "analysis.delta", data: { text: "x" } });
    expect(late.analysis).toBe("Plantilla");
  });
});

describe("reconstrucción", () => {
  it("restaura el análisis guardado", () => {
    const s = turnFromEvents(
      [...base, { type: "analysis", data: { text: "Subió 12 %", source: "llm" } }],
      "",
    );
    expect(s.analysis).toBe("Subió 12 %");
    expect(s.analysisSource).toBe("llm");
  });
  it("una conversación antigua queda sin análisis", () => {
    const [m] = messagesFromStored([
      { role: "user", content: "hola" },
      { role: "assistant", content: "Vendiste 25.", events: base },
    ] as never);
    expect(m.turn.analysis).toBe("");
    expect(m.turn.analysisSource).toBeNull();
  });
});

describe("AnalysisCard", () => {
  it("no aparece sin análisis en un turno terminado", () => {
    view([...base, completed]);
    expect(screen.queryByRole("region", { name: "Análisis" })).toBeNull();
  });
  it("no pinta tarjeta antes del primer evento de análisis", () => {
    view(base);
    expect(screen.queryByRole("region", { name: "Análisis" })).toBeNull();
  });
  it("muestra carga mientras llegan los deltas", () => {
    view([...base, { type: "analysis.delta", data: { text: "Sub" } }]);
    expect(screen.getByRole("region", { name: "Análisis" })).toHaveAttribute("aria-busy", "true");
    expect(screen.getByText("Analizando el resultado…")).toBeInTheDocument();
  });
  it("escribe el texto en vivo, sin aria-live", () => {
    view([...base, { type: "analysis.delta", data: { text: "Subió" } }]);
    const card = screen.getByRole("region", { name: "Análisis" });
    expect(card).toHaveTextContent("Subió");
    expect(card.querySelector("[aria-live]")).toBeNull();
  });
  it("etiqueta el origen y va después de la respuesta", () => {
    view([
      ...base,
      { type: "analysis", data: { text: "Subió 12 %", source: "template" } },
      completed,
    ]);
    expect(screen.getByText("Generado con una plantilla, sin modelo")).toBeInTheDocument();
    const answer = screen.getByText("Vendiste 25.");
    const card = screen.getByRole("region", { name: "Análisis" });
    expect(answer.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
  it("muestra el error si el turno falla tras empezar el análisis", () => {
    view([
      ...base,
      { type: "analysis.delta", data: { text: "Sub" } },
      { type: "error", data: { code: "x", message: "Falló", recoverable: false } },
    ]);
    expect(screen.getByText("No se pudo generar el análisis.")).toBeInTheDocument();
  });
  it("no muestra tarjeta si el turno falla sin eventos de análisis", () => {
    view([...base, { type: "error", data: { code: "x", message: "Falló", recoverable: false } }]);
    expect(screen.queryByRole("region", { name: "Análisis" })).toBeNull();
  });
});
