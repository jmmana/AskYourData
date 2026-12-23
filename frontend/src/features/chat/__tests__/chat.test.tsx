import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/features/auth/AuthProvider";
import { ChatPage } from "../ChatPage";
import { buildSuggestions } from "../suggestions";

const semantic = {
  version: 1,
  model: {
    metrics: [
      { name: "ventas_netas", label: "Ventas netas" },
      { name: "ticket_promedio", label: "Ticket promedio", requires_period: false },
    ],
    security: { roles: [{ name: "gerencia_general" }] },
  },
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

const encoder = new TextEncoder();

function sse(events: [string, unknown][], keepOpen: boolean) {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const [type, data] of events) {
        controller.enqueue(encoder.encode(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`));
      }
      if (!keepOpen) controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

const SALES_DATASOURCE = { id: "ds1", name: "Ventas", dialect: "sqlite", privacy: "aggregates" };

function demo(id: string, datasourceId: string | null) {
  return {
    id,
    name: id,
    description: "",
    tables: 7,
    approx_size_mb: 2,
    approx_seconds: 5,
    uses_internet: false,
    status: datasourceId ? "loaded" : "available",
    datasource_id: datasourceId,
  };
}

/** `GET /demos` con la demo de ventas cargada como `ds1`. */
const SALES_DEMO_LOADED = [demo("ventas", "ds1"), demo("omnicanal", null)];

function stubApi(
  options: {
    keepOpen?: boolean;
    isAdmin?: boolean;
    firstTurn?: "network" | "fatal";
    /** Eventos de cada turno, en orden. */
    turns?: [string, unknown][][];
    datasources?: object[];
    /** Respuesta de `GET /demos`; «error» responde 500. Por defecto, ninguna demo cargada. */
    demos?: object[] | "error";
  } = {},
) {
  const {
    keepOpen = false,
    isAdmin = true,
    firstTurn,
    turns,
    datasources = [SALES_DATASOURCE],
    demos = [demo("ventas", null), demo("omnicanal", null)],
  } = options;
  let chatCalls = 0;
  const calls: { url: string; method: string; body?: string }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, method: init?.method ?? "GET", body: init?.body as string | undefined });
      if (url.endsWith("/auth/me"))
        return json({ id: "1", email: "ana@example.com", is_admin: isAdmin });
      if (url.endsWith("/auth/refresh"))
        return json({
          access_token: "jwt",
          expires_in: 900,
          user: { id: "1", email: "ana@example.com", is_admin: isAdmin },
        });
      if (url.endsWith("/chat/stream")) chatCalls += 1;
      if (url.endsWith("/chat/stream") && turns) return sse(turns[chatCalls - 1] ?? [], false);
      if (url.endsWith("/chat/stream") && chatCalls === 1 && firstTurn === "network")
        throw new TypeError("Fallo de red");
      if (url.endsWith("/chat/stream") && chatCalls === 1 && firstTurn === "fatal")
        return sse(
          [
            ["turn.started", { turn_id: "t1", conversation_id: "c1" }],
            ["error", { code: "sql_rejected", message: "Consulta rechazada.", recoverable: false }],
          ],
          false,
        );
      if (url.endsWith("/chat/stream"))
        return sse(
          [
            ["turn.started", { turn_id: "t1", conversation_id: "c1" }],
            ...(keepOpen
              ? []
              : ([
                  ["answer", { text: "Vendiste 10." }],
                  [
                    "turn.completed",
                    { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 5 },
                  ],
                ] as [string, unknown][])),
          ],
          keepOpen,
        );
      if (url.includes("/cancel")) return json({ turn_id: "t1", status: "cancelled" });
      if (url.endsWith("/semantic")) return json(semantic);
      if (url.endsWith("/metrics")) return json({ metrics: semantic.model.metrics });
      if (url.endsWith("/api/v1/datasources")) return json(datasources);
      if (url.endsWith("/api/v1/demos"))
        return demos === "error"
          ? json({ error: { code: "internal", message: "Fallo interno" } }, 500)
          : json(demos);
      if (url.endsWith("/api/v1/providers"))
        return json([{ id: "p1", name: "Simulado", kind: "fake", model: "fake-1" }]);
      return json({});
    }),
  );
  return calls;
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <AuthProvider>
        <ChatPage />
      </AuthProvider>
    </QueryClientProvider>,
  );
}

const chatBody = (calls: { url: string; body?: string }[]) =>
  JSON.parse(calls.find((c) => c.url.endsWith("/chat/stream"))?.body ?? "null");

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("buildSuggestions", () => {
  it("genera preguntas desde las métricas y cae a una genérica sin ellas", () => {
    expect(buildSuggestions(semantic.model.metrics)).toEqual([
      "Muéstrame ventas netas de este mes",
      "Muéstrame ticket promedio",
    ]);
    expect(buildSuggestions([])).toHaveLength(1);
  });
});

describe("ChatPage", () => {
  it("sin acceso a ninguna fuente explica qué hacer a quien no administra", async () => {
    stubApi({ isAdmin: false, datasources: [] });
    renderPage();
    expect(
      await screen.findByText("Aún no tienes acceso a ninguna base de datos"),
    ).toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
  });

  it("muestra el estado vacío con preguntas sugeridas y la barra superior", async () => {
    stubApi();
    renderPage();
    expect(
      await screen.findByRole("button", { name: /Muéstrame ventas netas de este mes/ }),
    ).toBeInTheDocument();
    expect(await screen.findByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1");
    expect(screen.getByRole("combobox", { name: "Modelo de IA" })).toBeInTheDocument();
    expect(await screen.findByRole("combobox", { name: "Rol" })).toBeInTheDocument();
    expect(await screen.findByTestId("privacy-level")).toHaveTextContent("Privacidad: Agregados");
  });

  it("quien no es administrador recibe sugerencias sin leer el modelo completo", async () => {
    const calls = stubApi({ isAdmin: false });
    renderPage();
    expect(
      await screen.findByRole("button", { name: /Muéstrame ventas netas de este mes/ }),
    ).toBeInTheDocument();
    expect(calls.some((c) => c.url.endsWith("/metrics"))).toBe(true);
    expect(calls.some((c) => c.url.endsWith("/semantic"))).toBe(false);
    // El diagrama sale del modelo completo: sin permiso saldría vacío.
    expect(screen.queryByRole("button", { name: /diagrama/i })).toBeNull();
    expect(screen.queryByRole("combobox", { name: "Rol" })).not.toBeInTheDocument();
  });

  it("una pregunta sugerida se envía como mensaje", async () => {
    const calls = stubApi();
    renderPage();
    await userEvent.click(
      await screen.findByRole("button", { name: /Muéstrame ticket promedio/ }),
    );
    expect(await screen.findByText("Vendiste 10.")).toBeInTheDocument();
    expect(chatBody(calls)).toMatchObject({ datasource_id: "ds1", message: "Muéstrame ticket promedio" });
  });

  it("Enter envía y Shift+Enter hace salto de línea", async () => {
    const calls = stubApi();
    renderPage();
    await screen.findByRole("combobox", { name: "Fuente de datos" });
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"));
    const box = screen.getByLabelText("Pregunta");
    await userEvent.type(box, "¿Cuánto vendí?{Shift>}{Enter}{/Shift}hoy");
    expect(box).toHaveValue("¿Cuánto vendí?\nhoy");
    expect(calls.some((c) => c.url.endsWith("/chat/stream"))).toBe(false);

    await userEvent.type(box, "{Enter}");
    expect(await screen.findByText("Vendiste 10.")).toBeInTheDocument();
    expect(chatBody(calls).message).toBe("¿Cuánto vendí?\nhoy");
    expect(box).toHaveValue("");
  });

  it("la tabla pedida antes de dos aclaraciones se respeta en el resultado", async () => {
    const started = ["turn.started", { turn_id: "t1", conversation_id: "c1" }] as [string, unknown];
    const done = [
      "turn.completed",
      { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 5 },
    ] as [string, unknown];
    const clarify = (question: string, option: string, slot: string): [string, unknown][] => [
      started,
      ["clarification", { question, options: [option], slot }],
      done,
    ];
    stubApi({
      turns: [
        clarify("¿Qué métrica?", "Ventas netas (con IVA)", "metric"),
        clarify("¿De qué periodo?", "Este año", "period"),
        [
          started,
          [
            "result",
            {
              columns: ["sucursal", "ventas"],
              rows: [["Norte", 5], ["Sur", 20]],
              row_count: 2,
              truncated: false,
              elapsed_ms: 3,
            },
          ],
          ["answer", { text: "Vendiste 25." }],
          done,
        ],
      ],
    });
    renderPage();
    await waitFor(() =>
      expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"),
    );
    await userEvent.type(
      screen.getByLabelText("Pregunta"),
      "Muéstrame la tabla de ventas por sucursal{Enter}",
    );
    await userEvent.click(await screen.findByRole("button", { name: "Ventas netas (con IVA)" }));
    await userEvent.click(await screen.findByRole("button", { name: "Este año" }));
    expect(await screen.findByText("Vendiste 25.")).toBeInTheDocument();
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tabla" })).toHaveAttribute("aria-pressed", "true");
  });

  it("Esc cancela el turno en curso y vuelve a habilitar el compositor", async () => {
    const calls = stubApi({ keepOpen: true });
    renderPage();
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"));
    const box = screen.getByLabelText("Pregunta");
    await userEvent.type(box, "hola{Enter}");
    await waitFor(() => expect(box).toBeDisabled());

    await userEvent.keyboard("{Escape}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Turno cancelado.");
    await waitFor(() => expect(box).toBeEnabled());
    expect(
      calls.some((c) => c.url.endsWith("/chat/t1/cancel") && c.method === "POST"),
    ).toBe(true);
  });

  it("ante un error de red ofrece «Reintentar» y reenvía la misma pregunta", async () => {
    const calls = stubApi({ firstTurn: "network" });
    renderPage();
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"));
    await userEvent.type(screen.getByLabelText("Pregunta"), "¿Cuánto vendí?{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Fallo de red");

    await userEvent.click(screen.getByRole("button", { name: "Reintentar" }));
    expect(await screen.findByText("Vendiste 10.")).toBeInTheDocument();
    const bodies = calls
      .filter((c) => c.url.endsWith("/chat/stream"))
      .map((c) => JSON.parse(c.body ?? "null"));
    expect(bodies).toHaveLength(2);
    expect(bodies[1]).toEqual(bodies[0]);
    expect(screen.queryByRole("button", { name: "Reintentar" })).not.toBeInTheDocument();
  });

  it("ante un error no recuperable no muestra «Reintentar»", async () => {
    stubApi({ firstTurn: "fatal" });
    renderPage();
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"));
    await userEvent.type(screen.getByLabelText("Pregunta"), "hola{Enter}");
    expect(await screen.findByRole("alert")).toHaveTextContent("Consulta rechazada.");
    expect(screen.queryByRole("button", { name: "Reintentar" })).not.toBeInTheDocument();
  });

  it("permite abrir el banco de preguntas desde el compositor y enviar una pregunta", async () => {
    const calls = stubApi({ demos: SALES_DEMO_LOADED });
    renderPage();
    await waitFor(() =>
      expect(screen.getByRole("combobox", { name: "Fuente de datos" })).toHaveValue("ds1"),
    );
    const bankBtn = await screen.findByRole("button", { name: "Banco de preguntas" });
    await userEvent.click(bankBtn);
    expect(bankBtn).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(await screen.findByText("Top 10 productos más vendidos"));
    expect(await screen.findByText("Vendiste 10.")).toBeInTheDocument();
    expect(chatBody(calls).message).toBe("Top 10 productos más vendidos");
  });
});

describe("ChatPage: banco de preguntas de la demo de ventas", () => {
  const OWN = { id: "own", name: "Mi empresa", dialect: "postgresql", privacy: "aggregates" };
  const RETAIL = { id: "ds-omni", name: "Comercio omnicanal (demo)", dialect: "sqlite" };

  /** Espera a que la página haya pedido `/demos` y pintado las sugerencias genéricas. */
  async function waitForDemos(calls: { url: string }[]) {
    await waitFor(() => expect(calls.some((c) => c.url.endsWith("/api/v1/demos"))).toBe(true));
    await screen.findByRole("button", { name: /Muéstrame ventas netas de este mes/ });
  }

  function expectNoBank() {
    expect(screen.queryByText("Banco de preguntas demo")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Banco de preguntas" })).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "Tabla de ventas por sucursal y canal" }),
    ).not.toBeInTheDocument();
  }

  it("se muestra cuando la fuente elegida es la demo de ventas", async () => {
    stubApi({ demos: SALES_DEMO_LOADED });
    renderPage();
    expect(await screen.findByText("Banco de preguntas demo")).toBeInTheDocument();
    expect(
      screen.getByRole("button", { name: "Tabla de ventas por sucursal y canal" }),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Banco de preguntas" })).toBeInTheDocument();
  });

  it("se oculta con una base propia o con otra demo, aunque la de ventas esté cargada", async () => {
    const calls = stubApi({
      datasources: [OWN, SALES_DATASOURCE, RETAIL],
      demos: [demo("ventas", "ds1"), demo("omnicanal", "ds-omni")],
    });
    renderPage();
    await waitForDemos(calls);
    const select = screen.getByRole("combobox", { name: "Fuente de datos" });
    expect(select).toHaveValue("own");
    expectNoBank();

    await userEvent.selectOptions(select, "ds1");
    expect(await screen.findByRole("button", { name: "Banco de preguntas" })).toBeInTheDocument();

    await userEvent.selectOptions(select, "ds-omni");
    await waitFor(expectNoBank);
    // Las sugerencias genéricas, construidas con las métricas de la fuente, siguen ahí.
    expect(
      screen.getByRole("button", { name: /Muéstrame ventas netas de este mes/ }),
    ).toBeInTheDocument();
  });

  it("se oculta sin mostrar error si falla la lista de demos", async () => {
    const calls = stubApi({ demos: "error" });
    renderPage();
    await waitForDemos(calls);
    expectNoBank();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("quien no es administrador no pide la lista de demos ni ve el banco", async () => {
    const calls = stubApi({ isAdmin: false, demos: SALES_DEMO_LOADED });
    renderPage();
    await screen.findByRole("button", { name: /Muéstrame ventas netas de este mes/ });
    expectNoBank();
    expect(calls.some((c) => c.url.endsWith("/api/v1/demos"))).toBe(false);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
