import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AuthProvider } from "@/features/auth/AuthProvider";
import { DashboardsPage } from "./DashboardsPage";
import { createLimiter } from "./limiter";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const question = (id: string, name: string) => ({
  id,
  name,
  datasource_id: "ds1",
  kind: "metric",
  created_at: "2026-12-22T00:00:00Z",
});
const QUESTIONS = [question("q1", "Ventas"), question("q2", "Facturas"), question("q3", "Rota")];

interface Board {
  id: string;
  name: string;
  question_ids: string[];
  shared?: boolean;
  is_owner?: boolean;
  owner?: string;
  hidden_panels?: number;
}

/** Lo que responde la API: las preguntas completas y, si no se dice otra cosa, propio y privado. */
const served = (board: Board) => ({
  shared: false,
  is_owner: true,
  owner: "ana@example.com",
  hidden_panels: 0,
  ...board,
  questions: board.question_ids.flatMap((id) => QUESTIONS.find((q) => q.id === id) ?? []),
});

function renderPage({ boards = [] as Board[], questions = QUESTIONS, url = "/tableros" } = {}) {
  const calls: { url: string; method: string; body: Record<string, unknown> | null }[] = [];
  let stored = [...boards];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (target: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const body = init?.body ? (JSON.parse(init.body as string) as Record<string, unknown>) : null;
      calls.push({ url: target, method, body });
      const user = { id: "1", email: "ana@example.com", is_admin: false };
      if (target.endsWith("/auth/me")) return json(user);
      if (target.endsWith("/auth/refresh"))
        return json({ access_token: "jwt", expires_in: 900, user });
      if (target.endsWith("/saved-questions")) return json(questions);
      if (target.endsWith("/metrics")) return json({ metrics: [] });
      if (target.endsWith("/api/v1/chat")) {
        if (body?.saved_question_id === "q3")
          return json({ status: "rejected", error: { message: "La métrica ya no existe" } });
        const result = { columns: ["valor"], rows: [[10]], row_count: 1, truncated: false, format: "currency", currency: "COP" };
        const sql = { sql: "SELECT 10", metric: "ventas" };
        return json({ status: "answered", sql, period: { label: "Este mes" }, result, answer: "10" });
      }
      if (target.includes("/dashboards")) {
        const id = target.split("/dashboards/")[1];
        if (method === "GET") return json(stored.map(served));
        if (method === "DELETE") {
          stored = stored.filter((b) => b.id !== id);
          return new Response(null, { status: 204 });
        }
        const board = { id: id ?? "nuevo", ...body } as Board;
        stored = [...stored.filter((b) => b.id !== id), board];
        return json(served(board), id ? 200 : 201);
      }
      return json([]);
    }),
  );
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[url]}>
        <AuthProvider>
          <DashboardsPage />
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  const runs = () => calls.filter((c) => c.url.endsWith("/api/v1/chat"));
  return { calls, runs };
}

const click = async (name: string) => userEvent.click(await screen.findByRole("button", { name }));

afterEach(() => vi.unstubAllGlobals());

describe("tableros", () => {
  it("sin preguntas guardadas explica cómo empezar", async () => {
    renderPage({ questions: [] });
    expect(await screen.findByText("Primero guarda una pregunta")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Ir al chat" })).toHaveAttribute("href", "/chat");
    expect(screen.queryByRole("button", { name: "Nuevo tablero" })).not.toBeInTheDocument();
  });

  it("crea un tablero con los paneles en el orden elegido y los ejecuta sin historial", async () => {
    const { calls, runs } = renderPage();
    await click("Nuevo tablero");
    await userEvent.type(screen.getByLabelText("Nombre del tablero"), "Diario");
    await click("Añadir Ventas");
    await click("Añadir Facturas");
    await click("Subir Facturas");
    await click("Guardar");

    expect(await screen.findByRole("region", { name: "Ventas" })).toBeInTheDocument();
    expect(calls.find((c) => c.method === "POST" && c.url.endsWith("/dashboards"))?.body).toEqual({
      name: "Diario",
      question_ids: ["q2", "q1"],
      shared: false,
    });
    await waitFor(() => expect(runs()).toHaveLength(2));
    expect(runs()[0].body).toEqual({
      datasource_id: "ds1",
      message: "Facturas",
      saved_question_id: "q2",
      in_history: false,
    });
  });

  it("un panel que falla no afecta a los demás, y «Actualizar» repite todos", async () => {
    const { runs } = renderPage({
      boards: [{ id: "b1", name: "Diario", question_ids: ["q3", "q1", "borrada"] }],
    });
    const broken = await screen.findByRole("region", { name: "Rota" });
    expect(await within(broken).findByText("La métrica ya no existe")).toBeInTheDocument();
    const good = screen.getByRole("region", { name: "Ventas" });
    expect(await within(good).findByText(/Este mes · Actualizado a las/)).toBeInTheDocument();
    // Con la moneda, aunque quien mira no sea administrador.
    expect(await within(good).findByText(/^\$\s*10/)).toBeInTheDocument();
    expect(runs()).toHaveLength(2);

    await click("Actualizar");
    await waitFor(() => expect(runs()).toHaveLength(4));
  });

  it("abre el tablero de la URL y al eliminarlo muestra otro", async () => {
    renderPage({
      boards: [
        { id: "b1", name: "Diario", question_ids: ["q1"] },
        { id: "b2", name: "Mensual", question_ids: ["q2"] },
      ],
      url: "/tableros?tablero=b2",
    });
    expect(await screen.findByRole("region", { name: "Facturas" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Ventas" })).not.toBeInTheDocument();
    await click("Eliminar");
    await userEvent.click(
      within(await screen.findByRole("dialog")).getByRole("button", { name: "Eliminar" }),
    );
    expect(await screen.findByRole("region", { name: "Ventas" })).toBeInTheDocument();
  });

  it("comparte un tablero propio y avisa de que lo ven los demás", async () => {
    const { calls } = renderPage({ boards: [{ id: "b1", name: "Diario", question_ids: ["q1"] }] });
    await click("Editar");
    await userEvent.click(screen.getByRole("switch", { name: "Compartir con los demás usuarios" }));
    await click("Guardar");
    expect(await screen.findByText("Compartido con los demás usuarios")).toBeInTheDocument();
    expect(calls.find((c) => c.method === "PATCH")?.body).toEqual({
      name: "Diario",
      question_ids: ["q1"],
      shared: true,
    });
    await click("Eliminar");
    expect(await screen.findByText(/también para las demás personas/)).toBeInTheDocument();
  });

  it("uno compartido por otra persona se ve, pero no se edita ni se elimina", async () => {
    const { runs } = renderPage({
      questions: [],
      boards: [
        {
          id: "b1",
          name: "Equipo",
          question_ids: ["q1"],
          shared: true,
          is_owner: false,
          owner: "luis@example.com",
          hidden_panels: 2,
        },
      ],
    });
    expect(await screen.findByRole("region", { name: "Ventas" })).toBeInTheDocument();
    expect(screen.getByText(/Compartido por luis@example.com/)).toBeInTheDocument();
    expect(screen.getByText(/no tienes acceso a su fuente de datos: 2/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Actualizar" })).toBeInTheDocument();
    for (const name of ["Editar", "Eliminar", "Nuevo tablero"])
      expect(screen.queryByRole("button", { name })).not.toBeInTheDocument();
    await waitFor(() => expect(runs()[0].body?.saved_question_id).toBe("q1"));
  });

  it("no ejecuta más consultas a la vez que el máximo, aunque alguna falle", async () => {
    const limited = createLimiter(2);
    let running = 0;
    let peak = 0;
    const task = (i: number) => async () => {
      peak = Math.max(peak, (running += 1));
      await new Promise((resolve) => setTimeout(resolve, 1));
      running -= 1;
      if (i === 1) throw new Error("falla");
      return i;
    };
    const done = await Promise.allSettled([0, 1, 2, 3, 4].map((i) => limited(task(i))));
    expect(peak).toBe(2);
    expect(done.filter((d) => d.status === "fulfilled")).toHaveLength(4);
  });
});
