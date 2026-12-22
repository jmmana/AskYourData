import type { Page, Route } from "@playwright/test";

const DATASOURCE = { id: "ds1", name: "Ventas", dialect: "sqlite" };

/** `GET /demos`: la fuente `ds1` es la demo de ventas, así el chat ofrece su banco de preguntas. */
const DEMOS = [
  {
    id: "ventas",
    name: "Ventas (demo)",
    description: "Tienda pequeña.",
    tables: 7,
    approx_size_mb: 2,
    approx_seconds: 5,
    uses_internet: false,
    status: "loaded",
    datasource_id: DATASOURCE.id,
  },
  {
    id: "omnicanal",
    name: "Comercio omnicanal (demo)",
    description: "Comercio con varios canales.",
    tables: 12,
    approx_size_mb: 5,
    approx_seconds: 10,
    uses_internet: false,
    status: "available",
    datasource_id: null,
  },
];

const PROVIDER = {
  id: "p1",
  name: "Simulado",
  kind: "fake",
  model: "fake-1",
  config: {},
  secrets: {},
  params: {},
  tasks: ["planner", "sql", "answer", "suggest"],
  is_default: true,
  managed_by: "ui",
};

const CATALOG = [
  {
    kind: "fake",
    label: "Proveedor simulado",
    category: "local",
    fields: [],
    suggested_models: ["fake-1"],
    docs_url: "https://example.com/docs",
    notes: null,
  },
];

const SEMANTIC = {
  version: 1,
  created_by: "admin@example.com",
  created_at: "2025-01-15T10:00:00Z",
  model: {
    version: 1,
    name: "Ventas",
    business_context: "Ventas de una tienda.",
    settings: { timezone: "America/Bogota", currency: "COP", locale: "es-CO" },
    tables: [
      {
        name: "ventas",
        description: "Una fila por venta.",
        columns: [
          { name: "id", role: "id" },
          { name: "total", role: "measure" },
        ],
      },
    ],
    relationships: [],
  },
};

function json(route: Route, body: unknown, status = 200): Promise<void> {
  return route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
}

function sse(events: [string, unknown][]): string {
  return events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");
}

const TURN = { turn_id: "t1", conversation_id: "c1" };
const DONE = { usage: { tokens_in: 1, tokens_out: 1, cost_usd: 0 }, elapsed_ms: 10 };

/** Primer turno: pide el periodo; el segundo (tras elegir «Este mes») responde con un resultado. */
function chatStream(message: string): string {
  if (message === "Ventas y costos por sucursal") {
    return sse([
      ["turn.started", TURN],
      [
        "sql",
        {
          sql: "SELECT sucursal, SUM(total) AS ventas, SUM(costo) AS costos FROM ventas GROUP BY sucursal",
          dialect: "sqlite",
          origin: "catalog",
          filters_applied: [],
        },
      ],
      [
        "result",
        {
          columns: ["sucursal", "ventas", "costos"],
          rows: [
            ["Medellín", 7200000, 3900000],
            ["Bogotá", 4800000, 2100000],
            ["Cali", 1500000, 900000],
          ],
          row_count: 3,
          truncated: false,
          elapsed_ms: 5,
        },
      ],
      ["answer", { text: "Medellín es la sucursal que más vende." }],
      ["turn.completed", DONE],
    ]);
  }
  if (message === "Este mes") {
    return sse([
      ["turn.started", TURN],
      ["step", { id: "s1", label: "Consultando ventas", status: "done" }],
      [
        "sql",
        {
          sql: "SELECT SUM(total) AS ventas FROM ventas",
          dialect: "sqlite",
          origin: "catalog",
          filters_applied: [],
          period: "este mes",
        },
      ],
      [
        "result",
        { columns: ["ventas"], rows: [[1250000]], row_count: 1, truncated: false, elapsed_ms: 5 },
      ],
      ["answer", { text: "Este mes vendiste 1.250.000." }],
      ["turn.completed", DONE],
    ]);
  }
  return sse([
    ["turn.started", TURN],
    [
      "clarification",
      { question: "¿De qué periodo?", options: ["Este mes", "Mes pasado", "Este año"], slot: "period" },
    ],
    ["turn.completed", DONE],
  ]);
}

/** Simula toda la API bajo `/api/v1` con una sesión de administrador. */
export async function mockApi(page: Page): Promise<void> {
  await page.route("**/api/v1/**", (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.replace("/api/v1", "");
    if (path === "/auth/refresh" || path === "/auth/login") {
      return json(route, {
        access_token: "token-de-prueba",
        expires_in: 900,
        user: { id: "u1", email: "admin@example.com", is_admin: true },
      });
    }
    if (path === "/auth/me") {
      return json(route, { id: "u1", email: "admin@example.com", is_admin: true });
    }
    if (path === "/chat/stream") {
      const { message } = request.postDataJSON() as { message: string };
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: chatStream(message),
      });
    }
    if (path === "/datasources") return json(route, [DATASOURCE]);
    if (path === "/datasources/ds1/metrics") {
      return json(route, { metrics: [{ name: "ventas", label: "Ventas" }] });
    }
    if (path === "/datasources/ds1/semantic") return json(route, SEMANTIC);
    if (path === "/datasources/ds1/semantic/versions") {
      return json(route, [{ version: 1, created_by: "admin@example.com", created_at: SEMANTIC.created_at }]);
    }
    if (path === "/demos") return json(route, DEMOS);
    if (path === "/providers") return json(route, [PROVIDER]);
    if (path === "/providers/catalog") return json(route, CATALOG);
    if (path === "/conversations") return json(route, []);
    return json(route, { error: { code: "not_found", message: "No encontrado" } }, 404);
  });
}
