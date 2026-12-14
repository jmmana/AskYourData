import { describe, expect, it } from "vitest";
import type { StoredMessage } from "../api";
import { messagesFromStored, requestedViews } from "../rebuild";
import type { TurnStatus } from "../turnReducer";

const turn = (question: string, status: TurnStatus) => ({ question, turn: { status } });

describe("requestedViews", () => {
  it("una cadena de dos aclaraciones conserva la tabla pedida al empezar", () => {
    const views = requestedViews([
      turn("Muéstrame la tabla de ventas por sucursal y canal", "clarifying"),
      turn("Ventas netas (con IVA)", "clarifying"),
      turn("Este año", "completed"),
    ]);
    expect(views[2]).toBe("table");
  });

  it("una pregunta nueva tras un turno respondido no hereda la vista", () => {
    const views = requestedViews([
      turn("Muéstrame la tabla de ventas por sucursal y canal", "clarifying"),
      turn("Este año", "completed"),
      turn("¿Cuánto vendí ayer?", "completed"),
    ]);
    expect(views).toEqual(["table", "table", null]);
  });

  it("lo que pide la última pregunta gana a lo que pidió la cadena", () => {
    const views = requestedViews([
      turn("Muéstrame la tabla de ventas por sucursal", "clarifying"),
      turn("Este año, en un gráfico circular", "completed"),
    ]);
    expect(views[1]).toBe("pie");
  });

  it("la cadena se corta en el primer turno que no fue aclaración", () => {
    const views = requestedViews([
      turn("Lista de sucursales", "completed"),
      turn("¿Y las ventas?", "clarifying"),
      turn("Este mes", "completed"),
    ]);
    expect(views[2]).toBeNull();
    expect(
      requestedViews([
        turn("Muéstrame la tabla de ventas", "clarifying"),
        turn("Ventas netas", "error"),
        turn("Este mes", "completed"),
      ])[2],
    ).toBeNull();
  });

  it("también funciona con una conversación reconstruida del historial", () => {
    const stored: StoredMessage[] = [
      { id: "1", role: "user", content: "Muéstrame la tabla de ventas por sucursal", created_at: "" },
      {
        id: "2",
        role: "assistant",
        content: "¿Qué métrica?",
        created_at: "",
        events: [
          {
            type: "clarification",
            data: { question: "¿Qué métrica?", options: ["Ventas netas"], slot: "metric" },
          },
        ],
      },
      { id: "3", role: "user", content: "Ventas netas", created_at: "" },
      {
        id: "4",
        role: "assistant",
        content: "¿De qué periodo?",
        created_at: "",
        events: [
          {
            type: "clarification",
            data: { question: "¿De qué periodo?", options: ["Este año"], slot: "period" },
          },
        ],
      },
      { id: "5", role: "user", content: "Este año", created_at: "" },
      { id: "6", role: "assistant", content: "Vendiste 25.", created_at: "" },
    ];
    expect(requestedViews(messagesFromStored(stored))).toEqual(["table", "table", "table"]);
  });
});
