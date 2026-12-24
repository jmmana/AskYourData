import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Dashboard } from "./api";
import { ReportDialog } from "./ReportDialog";
import type { ReportSchedule } from "./reportApi";

const DASHBOARD = { id: "d1", name: "Diario" } as Dashboard;
const SAVED: ReportSchedule = {
  frequency: "monthly",
  day: 31,
  hour: 7,
  timezone: "America/Bogota",
  next_run_at: "2026-12-31T12:00:00Z",
  last_sent_at: null,
  last_error: "El servidor de correo falló",
};

function renderDialog(schedule: ReportSchedule | null, enabled = true) {
  const calls: { url: string; method: string; body: unknown }[] = [];
  let stored = schedule;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      const method = init?.method ?? "GET";
      const body = init?.body ? (JSON.parse(init.body as string) as object) : null;
      calls.push({ url, method, body });
      if (method === "POST") return new Response(null, { status: 202 });
      if (method === "DELETE") return new Response(null, { status: 204 });
      if (method === "PUT") stored = { ...SAVED, last_error: null, ...body };
      return new Response(JSON.stringify({ enabled, email: "ana@example.com", schedule: stored }));
    }),
  );
  const onClose = vi.fn();
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <ReportDialog dashboard={DASHBOARD} onClose={onClose} />
    </QueryClientProvider>,
  );
  return { calls, onClose };
}

afterEach(() => vi.unstubAllGlobals());

describe("recibir un tablero por correo", () => {
  it("lo programa con la zona horaria del navegador", async () => {
    const { calls } = renderDialog(null);
    expect(await screen.findByText(/Te llegará a ana@example.com/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Enviar ahora" })).not.toBeInTheDocument();
    await userEvent.selectOptions(screen.getByLabelText("Día de la semana"), "viernes");
    await userEvent.selectOptions(screen.getByLabelText("Hora"), "18:00");
    await userEvent.click(screen.getByRole("button", { name: "Guardar" }));

    expect(await screen.findByText(/Próximo envío/)).toBeInTheDocument();
    expect(calls.at(-1)).toEqual({
      url: "/api/v1/dashboards/d1/schedule",
      method: "PUT",
      body: {
        frequency: "weekly",
        day: 4,
        hour: 18,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
      },
    });
  });

  it("muestra el fallo del último envío, lo repite y lo quita", async () => {
    const { calls, onClose } = renderDialog(SAVED);
    expect(await screen.findByText(/El último envío falló/)).toBeInTheDocument();
    expect(screen.getByLabelText("Día del mes")).toHaveDisplayValue("Último");
    await userEvent.click(screen.getByRole("button", { name: "Enviar ahora" }));
    expect(await screen.findByText("Llegará en un minuto o dos.")).toBeInTheDocument();
    expect(calls.at(-1)?.url).toBe("/api/v1/dashboards/d1/schedule/send");
    await userEvent.click(screen.getByRole("button", { name: "Dejar de recibirlo" }));
    await vi.waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(calls.some((call) => call.method === "DELETE")).toBe(true);
  });

  it("sin servidor de correo dice a quién pedírselo", async () => {
    renderDialog(null, false);
    expect(await screen.findByText(/aún no envía correos/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Guardar" })).not.toBeInTheDocument();
  });
});
