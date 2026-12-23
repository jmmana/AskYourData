import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DiagramDialog } from "./DiagramDialog";

// React Flow no se dibuja en jsdom: un marcador deja elegir una columna y ver si se vuelve a montar.
const mounted = vi.hoisted(() => vi.fn());
vi.mock("@/components/SchemaFlowDiagram", async () => {
  const { useEffect } = await import("react");
  return {
    SchemaFlowDiagram: ({ onSelect }: { onSelect: (target: unknown) => void }) => {
      useEffect(() => mounted(), []);
      const column = { target_kind: "column", target_ref: "facturas.total" };
      return <button onClick={() => onSelect(column)}>elegir total</button>;
    },
  };
});

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });
const STORAGE = "askyourdata.diagramLayout.ds1";
const LAYOUT = { positions: { facturas: { x: 10, y: 20 } }, view: { layoutMode: "grid" } };
const TABLES = [
  { name: "facturas", columns: [{ name: "id" }, { name: "total" }] },
  { name: "clientes", columns: [{ name: "id" }] },
];
const RELATIONS = [{ from: "facturas.cliente_id", to: "clientes.id" }];
const note = (id: string, kind: string, ref: string, text: string) => ({
  id,
  target_kind: kind,
  target_ref: ref,
  text,
});
const comment = (id: string, text: string, resolved: boolean) => ({
  ...note(id, "table", "facturas", text),
  resolved,
  author: "ana@example.com",
  created_at: "2026-12-22T15:00:00Z",
  replies: [],
});

function renderDialog(fail = false) {
  const calls: { path: string; method: string; body: unknown }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const path = url.replace("/api/v1/datasources/ds1", "");
      const body = init?.body ? JSON.parse(init.body as string) : null;
      if (method !== "GET") {
        calls.push({ path, method, body });
        if (fail) return json({ error: { code: "x", message: "El destino no existe" } }, 422);
        return method === "DELETE" ? new Response(null, { status: 204 }) : json({});
      }
      if (path === "/notes")
        return json([
          note("n1", "column", "facturas.total", "incluye impuestos"),
          note("n2", "table", "clientes", "solo activos"),
        ]);
      if (path === "/comments")
        return json([comment("c1", "¿quién la carga?", false), comment("c2", "ya quedó", true)]);
      return json([{ id: "d1", name: "Cierre", layout: LAYOUT, updated_at: "2026-12-22T15:00:00Z" }]);
    }),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <DiagramDialog
        datasourceId="ds1"
        tables={TABLES}
        relationships={RELATIONS}
        onAskTable={vi.fn()}
        onClose={vi.fn()}
      />
    </QueryClientProvider>,
  );
  return calls;
}

const openPanel = async (name: string) => {
  await userEvent.click(screen.getByRole("button", { name }));
  return screen.getByRole("complementary", { name });
};

beforeEach(() => {
  mounted.mockClear();
  window.localStorage.clear();
});
afterEach(() => vi.unstubAllGlobals());

describe("Notas y comentarios del modelo", () => {
  it("sin elegir se ve todo; al elegir en el diagrama, solo lo de ese elemento", async () => {
    const calls = renderDialog();
    const panel = await openPanel("Notas y comentarios");
    expect(await within(panel).findByText("incluye impuestos")).toBeInTheDocument();
    expect(within(panel).getByText("solo activos")).toBeInTheDocument();
    expect(within(panel).queryByLabelText("Nueva nota")).toBeNull();

    await userEvent.click(screen.getByText("elegir total"));
    expect(within(panel).getByLabelText("Elemento")).toHaveValue("column:facturas.total");
    expect(within(panel).getByText("incluye impuestos")).toBeInTheDocument();
    expect(within(panel).queryByText("solo activos")).toBeNull();

    await userEvent.type(within(panel).getByLabelText("Nueva nota"), " en pesos ");
    await userEvent.click(within(panel).getByRole("button", { name: "Añadir nota" }));
    const target = { target_kind: "column", target_ref: "facturas.total" };
    expect(calls).toEqual([{ path: "/notes", method: "POST", body: { ...target, text: "en pesos" } }]);
    await waitFor(() => expect(within(panel).getByLabelText("Nueva nota")).toHaveValue(""));
  });

  it("una tabla muestra también lo de sus columnas, y se puede comentar una relación", async () => {
    const calls = renderDialog();
    const panel = await openPanel("Notas y comentarios");
    await within(panel).findByText("solo activos");
    const target = within(panel).getByLabelText("Elemento");
    await userEvent.selectOptions(target, "table:facturas");
    expect(within(panel).getByText("incluye impuestos")).toBeInTheDocument();

    const ref = "facturas.cliente_id->clientes.id";
    await userEvent.selectOptions(target, `relationship:${ref}`);
    await userEvent.type(within(panel).getByLabelText("Nuevo comentario"), "¿siempre?");
    await userEvent.click(within(panel).getByRole("button", { name: "Comentar" }));
    expect(calls[0]?.body).toEqual({
      target_kind: "relationship",
      target_ref: ref,
      text: "¿siempre?",
    });
  });

  it("responde, resuelve y deja ver los resueltos", async () => {
    const calls = renderDialog();
    const panel = await openPanel("Notas y comentarios");
    expect(await within(panel).findByText("¿quién la carga?")).toBeInTheDocument();
    expect(within(panel).queryByText("ya quedó")).toBeNull();
    await userEvent.click(within(panel).getByRole("button", { name: "Responder" }));
    await userEvent.type(within(panel).getByLabelText("Tu respuesta"), "Contabilidad");
    await userEvent.click(within(panel).getByRole("button", { name: "Responder" }));
    await userEvent.click(await within(panel).findByRole("button", { name: "Marcar resuelto" }));
    await userEvent.click(within(panel).getByRole("button", { name: "Ver resueltos (1)" }));
    await userEvent.click(within(panel).getByRole("button", { name: "Reabrir" }));
    expect(calls.map((c) => c.path)).toEqual([
      "/comments/c1/replies",
      "/comments/c1/resolve",
      "/comments/c2/reopen",
    ]);
  });

  it("si no se puede guardar, dice por qué y conserva lo escrito", async () => {
    renderDialog(true);
    const panel = await openPanel("Notas y comentarios");
    await userEvent.click(screen.getByText("elegir total"));
    await userEvent.type(within(panel).getByLabelText("Nueva nota"), "larga");
    await userEvent.click(within(panel).getByRole("button", { name: "Añadir nota" }));
    expect(await within(panel).findByText("El destino no existe")).toBeInTheDocument();
    expect(within(panel).getByLabelText("Nueva nota")).toHaveValue("larga");
  });
});

describe("Diagramas guardados", () => {
  it("guarda la disposición actual con un nombre", async () => {
    window.localStorage.setItem(
      STORAGE,
      JSON.stringify({ layoutMode: "flow", positions: { clientes: { x: 1, y: 2 } } }),
    );
    const calls = renderDialog();
    const panel = await openPanel("Diagramas guardados");
    await userEvent.type(within(panel).getByLabelText("Nombre"), "Ventas");
    await userEvent.click(within(panel).getByRole("button", { name: "Guardar" }));
    expect(calls[0]).toMatchObject({
      path: "/diagrams",
      body: {
        name: "Ventas",
        tables: ["facturas", "clientes"],
        layout: { positions: { clientes: { x: 1, y: 2 } }, view: { layoutMode: "flow" } },
      },
    });
    expect(await within(panel).findByText("Se guardó «Ventas».")).toBeInTheDocument();
  });

  it("al abrir uno, vuelve a montar el diagrama con esa disposición", async () => {
    renderDialog();
    const panel = await openPanel("Diagramas guardados");
    await userEvent.click(await within(panel).findByRole("button", { name: "Abrir" }));
    expect(JSON.parse(window.localStorage.getItem(STORAGE) ?? "{}")).toEqual({
      layoutMode: "grid",
      positions: { facturas: { x: 10, y: 20 } },
    });
    expect(mounted).toHaveBeenCalledTimes(2);
  });

  it("eliminar pide un segundo clic", async () => {
    const calls = renderDialog();
    const panel = await openPanel("Diagramas guardados");
    await userEvent.click(await within(panel).findByRole("button", { name: "Eliminar" }));
    expect(calls).toEqual([]);
    await userEvent.click(within(panel).getByRole("button", { name: "¿Eliminar?" }));
    expect(calls).toEqual([{ path: "/diagrams/d1", method: "DELETE", body: null }]);
  });
});
