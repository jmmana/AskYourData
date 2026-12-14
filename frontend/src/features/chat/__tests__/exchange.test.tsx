import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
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
    await screen.findByRole("img", { name: /barras/ });
    const after = (a: Node, b: Node) =>
      Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(after(answer, result)).toBe(true);
    expect(after(result, sql)).toBe(true);
    // Una vista a la vez: el gráfico sale por defecto y la tabla al elegirla en el selector.
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Tabla", pressed: false }));
    expect(screen.getByRole("table")).toBeInTheDocument();
  });
});
