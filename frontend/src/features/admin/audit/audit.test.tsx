import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import { App } from "@/app/App";
import { setAccessToken } from "@/features/auth/api";
import { AuditPage } from "./AuditPage";
import type { AuditEntry, AuditPrompt } from "./api";

const session = {
  access_token: "jwt",
  expires_in: 900,
  user: { id: "1", email: "admin@example.com", is_admin: true },
};

const entry: AuditEntry = {
  id: "r1",
  created_at: "2026-11-20T10:00:00Z",
  status: "ok",
  error_code: null,
  user_id: null,
  user_email: null,
  external_user_id: "cliente-9",
  api_key_id: "k1",
  api_key_name: "CRM",
  role: "gerencia_general",
  datasource_id: "d1",
  datasource: "ventas",
  semantic_version: 3,
  question: "¿Cuánto vendí este mes?",
  plan: { intent: "metric", metric: "ventas_netas" },
  origin: "catalog",
  sql_candidate: "SELECT SUM(total) FROM facturas",
  sql_final: "SELECT SUM(total) FROM facturas LIMIT 1000",
  filters_applied: { role: ["facturas: sucursal_id IN (1, 2)"] },
  summary_table: null,
  row_count: 1,
  provider_kind: "fake",
  model: "fake-1",
  tokens_in: 120,
  tokens_out: 30,
  cost_usd: "0.0031",
  elapsed_ms: 85,
  rating: null,
  rating_comment: null,
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), { status });
}

function stubApi(shown: AuditEntry = entry, prompts: AuditPrompt[] | null = null) {
  const urls: string[] = [];
  const fetchMock = vi.fn(async (url: string) => {
    if (url.endsWith("/auth/me")) return json(session.user);
    if (url.includes("/auth/")) return json(session);
    if (url.includes("/audit/export")) {
      urls.push(url);
      return new Response("fecha,estado\n", { status: 200 });
    }
    if (url.endsWith("/audit/r1/prompts")) {
      urls.push(url);
      return json({ prompts });
    }
    if (url.includes("/audit")) {
      urls.push(url);
      return json({ items: [shown], total: 1, page: 1, page_size: 25 });
    }
    if (url.includes("/datasources")) return json([{ id: "d1", name: "ventas" }]);
    return json([{ id: "k1", name: "CRM" }]);
  });
  vi.stubGlobal("fetch", fetchMock);
  return urls;
}

function renderPage() {
  render(
    <MemoryRouter initialEntries={["/auditoria"]}>
      <App />
    </MemoryRouter>,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  setAccessToken(null);
});

describe("auditoría", () => {
  it.each([
    ["write_request", "Pidió cambiar datos"],
    ["hidden_data", "Pidió un dato oculto"],
    ["out_of_scope", "Ajeno a los datos"],
  ])("un turno %s sale rechazado y dice por qué", async (code, label) => {
    stubApi({ ...entry, status: "rejected", error_code: code });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <AuditPage />
      </QueryClientProvider>,
    );
    const row = (await screen.findByText("¿Cuánto vendí este mes?")).closest("tr")!;
    expect(within(row).getByText("Rechazado")).toHaveAttribute("title", label);
    await userEvent.click(within(row).getByRole("button", { name: /Ver detalle/ }));
    expect(within(screen.getByRole("dialog")).getByText(label)).toBeInTheDocument();
  });

  it("un rechazo guardado antes como «ok» no sale como completado", async () => {
    stubApi({ ...entry, plan: { intent: "out_of_scope" } });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <AuditPage />
      </QueryClientProvider>,
    );
    const row = (await screen.findByText("¿Cuánto vendí este mes?")).closest("tr")!;
    expect(within(row).getByText("Rechazado")).toBeInTheDocument();
  });

  it("lista los turnos con usuario final, key, fuente y resultado", async () => {
    stubApi();
    renderPage();

    const row = (await screen.findByText("¿Cuánto vendí este mes?")).closest("tr")!;
    expect(within(row).getByText("cliente-9 (vía CRM)")).toBeInTheDocument();
    expect(within(row).getByText("Completado")).toBeInTheDocument();
    expect(screen.getByText(/1 turno · página 1 de 1/)).toBeInTheDocument();
  });

  it("filtra por key y estado y manda los filtros al backend", async () => {
    const urls = stubApi();
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("¿Cuánto vendí este mes?");

    await user.selectOptions(await screen.findByLabelText("API key"), "k1");
    await user.selectOptions(screen.getByLabelText("Estado"), "rejected");
    await user.click(screen.getByRole("button", { name: "Filtrar" }));

    await screen.findByText("¿Cuánto vendí este mes?");
    const last = urls.filter((u) => !u.includes("/export")).at(-1)!;
    expect(last).toContain("api_key_id=k1");
    expect(last).toContain("status=rejected");
  });

  it("muestra el detalle del turno con el SQL candidato, el final y la versión del modelo", async () => {
    stubApi();
    const user = userEvent.setup();
    renderPage();

    await user.click(await screen.findByRole("button", { name: /Ver detalle/ }));

    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText("ventas")).toBeInTheDocument();
    await user.click(within(dialog).getByRole("tab", { name: "SQL" }));
    expect(within(dialog).getByText("SELECT SUM(total) FROM facturas")).toBeInTheDocument();
    expect(
      within(dialog).getByText("SELECT SUM(total) FROM facturas LIMIT 1000"),
    ).toBeInTheDocument();
    expect(within(dialog).getByText(/facturas: sucursal_id IN \(1, 2\)/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("tab", { name: "Plan" }));
    expect(within(dialog).getByText(/"metric": "ventas_netas"/)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("tab", { name: "Uso de IA" }));
    expect(within(dialog).getByText("US$ 0.0031")).toBeInTheDocument();
    expect(within(dialog).getByText("Versión del modelo semántico")).toBeInTheDocument();
    expect(within(dialog).getByText("3")).toBeInTheDocument();
  });

  it.each<[string, AuditPrompt[] | null, RegExp[]]>([
    [
      "el texto de cada llamada",
      [
        { task: "planner", messages: [{ role: "system", content: "Reglas\n<modelo_semantico>\n### facturas\n</modelo_semantico>\nFin" }] },
        { task: "answer", messages: [{ role: "user", content: "Columnas: total" }] },
      ],
      [/1\. Entender la pregunta/, /^Reglas$/, /Modelo semántico \(tablas/, /### facturas/, /2\. Redactar la respuesta/, /Columnas: total/],
    ],
    ["que no se usó la IA", [], [/no usó la IA/]],
    ["que el turno es anterior", null, [/anterior a que se guardara/]],
  ])("«Enviado a la IA» muestra %s y se pide solo al abrirla", async (_, prompts, shown) => {
    const urls = stubApi(entry, prompts);
    const user = userEvent.setup();
    render(
      <QueryClientProvider client={new QueryClient()}>
        <AuditPage />
      </QueryClientProvider>,
    );
    await user.click(await screen.findByRole("button", { name: /Ver detalle/ }));
    expect(urls.some((u) => u.endsWith("/prompts"))).toBe(false);
    await user.click(screen.getByRole("tab", { name: "Enviado a la IA" }));
    for (const text of shown) expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it("exporta el CSV con los filtros vigentes", async () => {
    const urls = stubApi();
    Object.assign(URL, { createObjectURL: () => "blob:x", revokeObjectURL: () => undefined });
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("¿Cuánto vendí este mes?");

    await user.click(screen.getByRole("button", { name: /Exportar CSV/ }));

    await vi.waitFor(() => expect(urls.some((u) => u.includes("/audit/export"))).toBe(true));
  });
});
