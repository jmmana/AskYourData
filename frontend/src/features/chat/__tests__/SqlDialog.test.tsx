import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { formatSql } from "../formatSql";
import { SqlDialog } from "../SqlDialog";
import { SqlTabs } from "../SqlTabs";
import type { SqlData, SqlDiagram } from "../types";

// React Flow no se dibuja en jsdom: el diagrama se reemplaza por un marcador con sus tablas.
vi.mock("../SqlDiagramView", () => ({
  SqlDiagramView: ({ diagram }: { diagram: SqlDiagram }) => (
    <div data-testid="diagrama">{diagram.tables.map((t) => t.name).join(",")}</div>
  ),
}));

const diagram: SqlDiagram = {
  tables: [
    { ref: "ventas_mensuales", name: "ventas_mensuales", columns: [{ name: "sucursal_id", key: true, uses: ["join"] }] },
    { ref: "sucursales", name: "sucursales", columns: [{ name: "id", key: true, uses: ["join"] }] },
  ],
  joins: [
    {
      kind: "INNER",
      left_ref: "ventas_mensuales",
      left_column: "sucursal_id",
      right_ref: "sucursales",
      right_column: "id",
      condition: "sucursales.id = ventas_mensuales.sucursal_id",
    },
  ],
};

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

  it("«Diagrama» junto a «SQL» abre el diagrama de la consulta y se puede pasar al SQL", async () => {
    const user = userEvent.setup();
    render(<SqlDialog sql={{ ...base, diagram }} DiagramTabs={SqlTabs} />);
    const trigger = screen.getByRole("button", { name: "Ver el diagrama de la consulta" });
    expect(trigger).toHaveTextContent("Diagrama");

    await user.click(trigger);
    const dialog = screen.getByRole("dialog");
    expect(await within(dialog).findByRole("tab", { name: /Diagrama/ })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(await within(dialog).findByTestId("diagrama")).toHaveTextContent("ventas_mensuales,sucursales");

    await user.click(within(dialog).getByRole("tab", { name: /SQL/ }));
    await waitFor(() => expect(dialog.querySelector("code")?.textContent).toContain("SELECT"));
    await user.keyboard("{Escape}");
    expect(trigger).toHaveFocus();
  });

  it("el botón «SQL» abre la pestaña del SQL aunque haya diagrama", async () => {
    const user = userEvent.setup();
    render(<SqlDialog sql={{ ...base, diagram }} DiagramTabs={SqlTabs} />);
    await user.click(screen.getByRole("button", { name: "Ver la consulta SQL" }));
    expect(await within(screen.getByRole("dialog")).findByRole("tab", { name: /SQL/ })).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });

  it("sin diagrama, o en el widget embebido, solo está el botón «SQL»", () => {
    const { rerender } = render(<SqlDialog sql={base} DiagramTabs={SqlTabs} />);
    expect(screen.queryByRole("button", { name: /diagrama/i })).toBeNull();
    rerender(<SqlDialog sql={{ ...base, diagram }} />);
    expect(screen.queryByRole("button", { name: /diagrama/i })).toBeNull();
  });

  it("usa el dialecto de la fuente al formatear", () => {
    expect(formatSql("select top 1 [a] from t", "mssql")).toContain("[a]");
    expect(formatSql("select 1", "desconocido")).toContain("SELECT");
  });
});
