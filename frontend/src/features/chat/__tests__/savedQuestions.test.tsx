import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/features/auth/AuthProvider";
import { ChatPage } from "../ChatPage";
import { fullQuestion } from "../rebuild";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

function sse(events: [string, unknown][]) {
  const text = events.map(([type, data]) => `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);
  return new Response(text.join(""), { headers: { "Content-Type": "text/event-stream" } });
}

const DONE = { usage: { tokens_in: 0, tokens_out: 0, cost_usd: 0 }, elapsed_ms: 5 };
const RESULT = { columns: ["valor"], rows: [[10]], row_count: 1, truncated: false, elapsed_ms: 1 };
const SAVED = {
  id: "q1",
  name: "Ventas del mes",
  datasource_id: "ds2",
  kind: "metric",
  created_at: "2026-12-22T00:00:00Z",
};

function renderChat({ saved = [] as object[], saveStatus = 201 } = {}) {
  const calls: { url: string; method: string; body: Record<string, unknown> | null }[] = [];
  const stored = [...saved];
  let turns = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const body = init?.body ? (JSON.parse(init.body as string) as Record<string, unknown>) : null;
      calls.push({ url, method, body });
      const user = { id: "1", email: "ana@example.com", is_admin: false };
      if (url.endsWith("/auth/me")) return json(user);
      if (url.endsWith("/auth/refresh")) return json({ access_token: "jwt", expires_in: 900, user });
      if (url.endsWith("/chat/stream")) {
        turns += 1;
        const start = { turn_id: `t${turns}`, conversation_id: "c1" };
        return sse([
          ["turn.started", start],
          ["result", RESULT],
          ["answer", { text: `Respuesta ${turns}.` }],
          ["turn.completed", DONE],
        ]);
      }
      if (url.includes("/saved-questions")) {
        if (method === "GET") return json(stored);
        if (method === "DELETE") {
          stored.length = 0;
          return new Response(null, { status: 204 });
        }
        if (saveStatus !== 201)
          return json({ error: { code: "saved_question_limit", message: "Llegaste al máximo" } }, 409);
        stored.push({ ...SAVED, name: body?.name });
        return json(SAVED, 201);
      }
      if (url.endsWith("/metrics")) return json({ metrics: [] });
      if (url.endsWith("/api/v1/datasources"))
        return json([
          { id: "ds1", name: "Ventas", dialect: "sqlite", privacy: "aggregates" },
          { id: "ds2", name: "Otra", dialect: "sqlite", privacy: "aggregates" },
        ]);
      return json([]);
    }),
  );
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <AuthProvider>
        <ChatPage />
      </AuthProvider>
    </QueryClientProvider>,
  );
  return calls;
}

async function askSomething(text: string) {
  const box = await screen.findByRole("textbox", { name: /pregunta/i });
  await waitFor(() => expect(box).toBeEnabled());
  await userEvent.type(box, `${text}{Enter}`);
}

afterEach(() => vi.unstubAllGlobals());

describe("preguntas guardadas", () => {
  it("guarda la pregunta de una respuesta, aparece en la barra y no se vuelve a ofrecer", async () => {
    const calls = renderChat();
    await askSomething("Ventas de este mes");
    await userEvent.click(await screen.findByRole("button", { name: "Guardar pregunta" }));

    const name = screen.getByLabelText("Nombre de la pregunta");
    expect(name).toHaveValue("Ventas de este mes");
    expect(name).toHaveFocus();
    await userEvent.clear(name);
    await userEvent.type(name, "Mi informe");
    await userEvent.click(screen.getByRole("button", { name: "Guardar" }));

    expect(await screen.findByRole("button", { name: "Mi informe" })).toBeInTheDocument();
    expect(calls.find((c) => c.method === "POST" && c.url.endsWith("/saved-questions"))?.body).toEqual(
      { conversation_id: "c1", message_id: "t1", name: "Mi informe" },
    );
    // Al preguntar más, la respuesta anterior se vuelve a montar: sigue como guardada.
    await askSomething("Otra");
    await screen.findByText("Respuesta 2.");
    expect(screen.getByText("Guardada en la barra lateral")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Guardar pregunta" })).toHaveLength(1);
  });

  it("si no se puede guardar, dice el motivo de la API", async () => {
    renderChat({ saveStatus: 409 });
    await askSomething("Ventas");
    await userEvent.click(await screen.findByRole("button", { name: "Guardar pregunta" }));
    await userEvent.click(screen.getByRole("button", { name: "Guardar" }));

    expect(await screen.findByText("Llegaste al máximo")).toBeInTheDocument();
  });

  it("un clic la repite en una conversación nueva, con su fuente", async () => {
    const calls = renderChat({ saved: [SAVED] });
    await askSomething("Primera");
    await screen.findByText("Respuesta 1.");
    await userEvent.click(screen.getByRole("button", { name: "Ventas del mes" }));

    expect(await screen.findByText("Respuesta 2.")).toBeInTheDocument();
    expect(screen.queryByText("Respuesta 1.")).not.toBeInTheDocument();
    expect(calls.filter((c) => c.url.endsWith("/chat/stream")).at(-1)?.body).toEqual({
      conversation_id: null,
      datasource_id: "ds2",
      message: "Ventas del mes",
      saved_question_id: "q1",
      view_as: null,
    });
  });

  it("se elimina tras confirmar", async () => {
    const calls = renderChat({ saved: [SAVED] });
    await userEvent.click(
      await screen.findByRole("button", { name: "Eliminar la pregunta guardada Ventas del mes" }),
    );
    await userEvent.click(screen.getByRole("button", { name: "Eliminar" }));

    await waitFor(() =>
      expect(screen.queryByRole("button", { name: "Ventas del mes" })).not.toBeInTheDocument(),
    );
    expect(calls.some((c) => c.method === "DELETE" && c.url.endsWith("/saved-questions/q1"))).toBe(true);
  });
});

describe("fullQuestion", () => {
  it("une la pregunta con sus aclaraciones", () => {
    const messages = [
      { question: "Hola", turn: { status: "completed" as const } },
      { question: "¿Cuánto vendí?", turn: { status: "clarifying" as const } },
      { question: "Este mes", turn: { status: "completed" as const } },
    ];
    expect(fullQuestion(messages, 2)).toBe("¿Cuánto vendí? · Este mes");
    expect(fullQuestion(messages, 0)).toBe("Hola");
  });
});
