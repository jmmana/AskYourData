// Los ejemplos de docs/INTEGRACION.md contra una instancia real con la demo.
// Se omite si no hay instancia: levanta ChatWithData con la demo y el proveedor simulado, crea una
// API key con alcance `chat` para la fuente `ventas` y exporta CHATWITHDATA_DEMO_URL y
// CHATWITHDATA_DEMO_API_KEY (y CHATWITHDATA_DEMO_ROLE si la key permite varios roles).
import { describe, expect, it } from "vitest";
import { ChatWithData } from "../src/index.js";

const url = process.env.CHATWITHDATA_DEMO_URL;
const apiKey = process.env.CHATWITHDATA_DEMO_API_KEY;
const user = { id: "u-123", role: process.env.CHATWITHDATA_DEMO_ROLE };

describe.skipIf(!url || !apiKey)("contra la demo", () => {
  it("chat con aclaración", async () => {
    const client = new ChatWithData({ baseUrl: url!, apiKey: apiKey! });
    let turn = await client.chat({ message: "¿Cuánto vendí?", datasource: "ventas", user });
    if (turn.status === "needs_clarification") {
      turn = await client.chat({ message: "Este mes", conversationId: turn.conversation_id, user });
    }
    expect(["answered", "rejected"]).toContain(turn.status);
  });

  it("streaming", async () => {
    const client = new ChatWithData({ baseUrl: url!, apiKey: apiKey! });
    const types: string[] = [];
    for await (const event of client.chatStream({
      datasource: "ventas",
      message: "¿Cuánto vendí este mes?",
      user,
    })) {
      types.push(event.type);
    }
    expect(types.at(-1) === "turn.completed" || types.includes("error")).toBe(true);
  });
});
