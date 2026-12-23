import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { vi } from "vitest";
import { RetentionDialog } from "./RetentionDialog";

function open(expired = { turns: 0, prompts: 0 }, audit_days: number | null = null) {
  const saved: unknown[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (_url: string, init?: RequestInit) => {
      if (init?.method === "PUT") saved.push(JSON.parse(String(init.body)));
      const current = { audit_days, prompts_days: null, total: 1200, oldest: "2026-01-05T12:00:00Z" };
      return new Response(JSON.stringify(init?.method === "GET" ? current : expired));
    }),
  );
  const onClose = vi.fn();
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RetentionDialog onClose={onClose} />
    </QueryClientProvider>,
  );
  return { saved, onClose };
}

afterEach(() => vi.unstubAllGlobals());

describe("retención de la auditoría", () => {
  it("por defecto guarda todo", async () => {
    open();
    expect(await screen.findByLabelText("Guardar los turnos")).toHaveDisplayValue("Siempre");
    expect(screen.getByLabelText("Guardar el texto enviado a la IA")).toHaveDisplayValue("Siempre");
    expect(screen.getByText(/turnos guardados/)).toBeInTheDocument();
  });

  it("avisa cuánto se borra antes de guardar", async () => {
    const user = userEvent.setup();
    const { saved, onClose } = open({ turns: 3, prompts: 1 });
    await user.selectOptions(await screen.findByLabelText("Guardar los turnos"), "1 año");
    expect(
      await screen.findByText(/3 turnos de la auditoría y el texto enviado a la IA de 1 turno/),
    ).toBeInTheDocument();
    expect(saved).toEqual([]);
    await user.click(screen.getByRole("button", { name: "Guardar y borrar" }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(saved).toEqual([{ audit_days: 365, prompts_days: null }]);
  });

  it("acepta otro plazo y no deja bajar del mínimo", async () => {
    const user = userEvent.setup();
    const { saved } = open(undefined, 45);
    const days = await screen.findByLabelText("Guardar los turnos: días");
    expect(days).toHaveValue(45);
    await user.clear(days);
    await user.type(days, "10");
    expect(screen.getByRole("button", { name: "Guardar" })).toBeDisabled();
    await user.clear(days);
    await user.type(days, "60");
    await waitFor(() => expect(screen.getByRole("button", { name: "Guardar" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Guardar" }));
    await waitFor(() => expect(saved).toEqual([{ audit_days: 60, prompts_days: null }]));
  });
});
