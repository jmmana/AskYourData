import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { formatSql } from "../formatSql";
import { SqlDialog } from "../SqlDialog";
import type { SqlData } from "../types";

const base: SqlData = {
  sql: "select sum(total) from ventas where fecha >= '2026-11-01'",
  dialect: "sqlite",
  origin: "catalog",
  summary_table: null,
  filters_applied: [],
};

afterEach(() => vi.restoreAllMocks());

describe("SqlDialog", () => {
  it("no muestra nada del SQL hasta abrir el modal", () => {
    render(<SqlDialog sql={base} />);
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.getByRole("button", { name: /SQL/ })).toBeInTheDocument();
  });

  it.each([
    { origin: "catalog", summary_table: null, filters_applied: [] },
    { origin: "llm", summary_table: "ventas_diarias", filters_applied: ["region = 'Norte'"] },
  ] as const)("muestra las insignias para %o", async (combo) => {
    const user = userEvent.setup();
    render(<SqlDialog sql={{ ...base, ...combo, filters_applied: [...combo.filters_applied] }} />);
    await user.click(screen.getByRole("button", { name: /SQL/ }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByText("SQLite")).toBeInTheDocument();
    expect(within(dialog).getByText("Solo lectura")).toBeInTheDocument();
    expect(within(dialog).getByText(combo.origin === "catalog" ? "Catálogo" : "IA")).toBeInTheDocument();
    expect(!!within(dialog).queryByText(/Tabla resumida/)).toBe(combo.summary_table !== null);
    expect(!!within(dialog).queryByText("Filtro de rol")).toBe(combo.filters_applied.length > 0);
  });

  it("formatea, copia con confirmación, cierra con Escape y devuelve el foco", async () => {
    const user = userEvent.setup();
    const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue();
    render(<SqlDialog sql={base} />);
    const trigger = screen.getByRole("button", { name: /SQL/ });
    await user.click(trigger);
    const dialog = screen.getByRole("dialog");
    await waitFor(() => expect(dialog.querySelector("code")?.textContent).toContain("SELECT"));
    await user.click(within(dialog).getByRole("button", { name: /Copiar/ }));
    expect(writeText).toHaveBeenCalledWith(formatSql(base.sql, "sqlite"));
    expect(await screen.findByText("Copiado")).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(trigger).toHaveFocus();
  });

  it("usa el dialecto de la fuente al formatear", () => {
    expect(formatSql("select top 1 [a] from t", "mssql")).toContain("[a]");
    expect(formatSql("select 1", "desconocido")).toContain("SELECT");
  });
});
