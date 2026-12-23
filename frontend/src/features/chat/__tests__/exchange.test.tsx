import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { CHARTS, findChart } from "@/test/findChart";
import { I18nProvider } from "@/lib/i18n";
import { Exchange } from "../Exchange";
import { initialTurnState, turnReducer, type TurnAction } from "../turnReducer";

const events: TurnAction[] = [
  { type: "turn.started", data: { turn_id: "t1", conversation_id: "c1" } },
  {
    type: "sql",
    data: { sql: "SELECT 1", dialect: "sqlite", origin: "catalog", filters_applied: [] },
  },
  {
    type: "result",
    data: {
      columns: ["sucursal", "ventas"],
      rows: [
        ["Norte", 5],
        ["Sur", 20],
      ],
      row_count: 2,
      truncated: false,
      elapsed_ms: 3,
    },
  },
  { type: "answer", data: { text: "Vendiste 25." } },
];

describe("Exchange", () => {
  it("pinta la respuesta, luego el resultado y al final el SQL", async () => {
    const turn = events.reduce(turnReducer, initialTurnState);
    render(
      <I18nProvider>
        <Exchange question="¿Cuánto vendí?" turn={turn} format={{ metricLabels: {} }} />
      </I18nProvider>,
    );
    const answer = screen.getByText("Vendiste 25.");
    const result = screen.getByRole("region", { name: /resultado/i });
    const sql = screen.getByRole("button", { name: /SQL/ });
    await findChart(/barras/);
    const after = (a: Node, b: Node) =>
      Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(after(answer, result)).toBe(true);
    expect(after(result, sql)).toBe(true);
    // Una vista a la vez: el gráfico sale por defecto y la tabla al elegirla en el selector.
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Tabla", pressed: false }));
    expect(screen.getByRole("table")).toBeInTheDocument();
  });

  it("empieza en la tabla cuando la pregunta la pide", async () => {
    const turn = events.reduce(turnReducer, initialTurnState);
    render(
      <I18nProvider>
        <Exchange
          question="Muéstrame la tabla de ventas por sucursal"
          turn={turn}
          format={{ metricLabels: {} }}
        />
      </I18nProvider>,
    );
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tabla" })).toHaveAttribute("aria-pressed", "true");
    expect(document.querySelector(CHARTS)).toBeNull();
  });

  it("la vista ya resuelta (p. ej. desde las aclaraciones previas) se impone a la pregunta", () => {
    const turn = events.reduce(turnReducer, initialTurnState);
    render(
      <I18nProvider>
        <Exchange question="Este año" turn={turn} format={{ metricLabels: {} }} requestedView="table" />
      </I18nProvider>,
    );
    expect(screen.getByRole("table")).toBeInTheDocument();
  });

  it("pinta el Markdown de la respuesta sin mostrar los asteriscos", () => {
    const answered: TurnAction[] = [
      ...events.slice(0, 1),
      { type: "answer", data: { text: "Por canal:\n\n**MAYORISTA:** 50\n**TIENDA:** 24" } },
    ];
    const turn = answered.reduce(turnReducer, initialTurnState);
    const { container } = render(
      <I18nProvider>
        <Exchange question="Ventas por canal" turn={turn} format={{ metricLabels: {} }} />
      </I18nProvider>,
    );
    expect(screen.getByText("MAYORISTA:").tagName).toBe("STRONG");
    expect(container.querySelector("article")?.textContent).not.toContain("**");
  });

  it("la pregunta de aclaración también se pinta con Markdown", () => {
    const clarifying: TurnAction[] = [
      ...events.slice(0, 1),
      {
        type: "clarification",
        data: { question: "¿De **qué** periodo?", options: ["Este mes", "Este año"], slot: "period" },
      },
    ];
    const turn = clarifying.reduce(turnReducer, initialTurnState);
    render(
      <I18nProvider>
        <Exchange question="¿Cuánto vendí?" turn={turn} format={{ metricLabels: {} }} live />
      </I18nProvider>,
    );
    expect(screen.getByText("qué").tagName).toBe("STRONG");
    expect(screen.getByRole("group", { name: "¿De qué periodo?" })).toBeInTheDocument();
  });

  it("lo que no se hace sale como aviso con título, y una respuesta normal no", () => {
    const answer = (refused?: boolean) =>
      turnReducer(initialTurnState, {
        type: "answer",
        data: { text: "Solo puedo consultar.", refused },
      });
    const view = (refused?: boolean) => (
      <I18nProvider>
        <Exchange question="Borra todo" turn={answer(refused)} format={{ metricLabels: {} }} />
      </I18nProvider>
    );
    const { rerender } = render(view(true));
    expect(screen.getByRole("status")).toHaveTextContent("No se puede hacerSolo puedo consultar.");
    rerender(view());
    expect(screen.getByText("Solo puedo consultar.")).toBeInTheDocument();
    expect(screen.queryByText("No se puede hacer")).toBeNull();
  });
});
