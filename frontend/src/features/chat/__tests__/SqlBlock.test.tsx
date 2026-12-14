import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { formatSql } from "../formatSql";
import { SqlBlock } from "../SqlBlock";
import type { SqlData } from "../types";

const base: SqlData = {
  sql: "select sum(total) from ventas where fecha >= '2026-11-01'",
  dialect: "sqlite",
  origin: "catalog",
  summary_table: null,
  filters_applied: [],
};

afterEach(() => vi.restoreAllMocks());

describe("SqlBlock", () => {
  const combos = [
    { origin: "catalog", summary_table: null, filters_applied: [] },
    { origin: "llm", summary_table: null, filters_applied: [] },
    { origin: "catalog", summary_table: "ventas_diarias", filters_applied: [] },
    { origin: "llm", summary_table: null, filters_applied: ["region = 'Norte'"] },
    { origin: "catalog", summary_table: "ventas_diarias", filters_applied: ["region = 'Norte'"] },
  ] as const;

  it.each(combos)("muestra las insignias para %o", (combo) => {
    render(<SqlBlock sql={{ ...base, ...combo, filters_applied: [...combo.filters_applied] }} />);
    expect(screen.getByText("SQLite")).toBeInTheDocument();
    expect(screen.getByText("Solo lectura")).toBeInTheDocument();
    expect(screen.getByText(combo.origin === "catalog" ? "Catálogo" : "IA")).toBeInTheDocument();
    const table = screen.queryByText(/Tabla resumida/);
    expect(!!table).toBe(combo.summary_table !== null);
    expect(!!screen.queryByText("Filtro de rol")).toBe(combo.filters_applied.length > 0);
  });

  it("muestra el acceso clickable 'SQL generado' sin mostrar el SQL inline hasta abrir el modal", () => {
    const { container } = render(<SqlBlock sql={base} streaming />);
    const trigger = screen.getByRole("button", { name: /SQL generado/ });
    expect(trigger).toBeInTheDocument();
    expect(screen.getByText("Ver consulta")).toBeInTheDocument();
    expect(container.querySelector("code")).toBeNull();
  });

  it("abre el modal con el SQL formateado, metadatos y copia con confirmación", async () => {
    const user = userEvent.setup();
    const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue();
    render(
      <SqlBlock
        sql={{
          ...base,
          metric: "ventas_netas",
          period: { label: "Este mes", start: "2026-11-01", end_exclusive: "2026-12-01" },
          summary_table: "ventas_diarias",
          filters_applied: ["region = 'Norte'"],
        }}
      />,
    );

    await user.click(screen.getByRole("button", { name: /SQL generado/ }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("SQL generado");
    expect(dialog).toHaveTextContent("ventas_netas");
    expect(dialog).toHaveTextContent("Este mes");
    expect(dialog).toHaveTextContent("region = 'Norte'");

    await waitFor(() => expect(dialog.querySelector("pre code")?.textContent).toContain("SELECT"));
    expect(dialog.querySelector("pre code")?.textContent).toContain("\n");

    const copyButtons = screen.getAllByRole("button", { name: /Copiar/ });
    await user.click(copyButtons[copyButtons.length - 1]!);
    expect(writeText).toHaveBeenCalledWith(formatSql(base.sql, "sqlite"));
    expect((await screen.findAllByText("Copiado")).length).toBeGreaterThan(0);
  });

  it("usa el dialecto de la fuente al formatear", () => {
    expect(formatSql("select top 1 [a] from t", "mssql")).toContain("[a]");
    expect(formatSql("select 1", "desconocido")).toContain("SELECT");
  });
});
