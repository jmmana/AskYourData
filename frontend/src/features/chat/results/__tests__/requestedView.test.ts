import { describe, expect, it } from "vitest";
import { requestedView } from "../requestedView";

describe("requestedView", () => {
  it.each([
    ["Muéstrame la tabla de ventas por sucursal y canal", "table"],
    ["MUÉSTRAME EL LISTADO DE CLIENTES", "table"],
    ["Lista los productos más vendidos", "table"],
    ["Show me a table of sales by store", "table"],
    ["list the top 10 products", "table"],
    ["Ventas por sucursal en barras", "bar"],
    ["Gráfico de barras de ventas por canal", "bar"],
    ["bar chart of sales by region", "bar"],
    ["Ventas por canal en un gráfico circular", "pie"],
    ["gráfica de torta por canal", "pie"],
    ["pie chart of revenue by channel", "pie"],
    ["Evolución de las ventas este año", "line"],
    ["evolucion de ventas", "line"],
    ["¿Cuál es la tendencia de pedidos?", "line"],
    ["sales trend by month", "line"],
    ["GRÁFICO DE LÍNEAS de ventas por mes", "line"],
    ["line chart of orders", "line"],
    ["Ventas por mes en un gráfico de área", "area"],
    ["area chart of revenue", "area"],
  ])("«%s» → %s", (question, view) => {
    expect(requestedView(question)).toBe(view);
  });

  it.each([
    "¿Cuánto vendí este mes?",
    "Ventas por línea de producto",
    "Ventas en línea por sucursal",
    "Ventas por área",
    "Ventas de torta de chocolate por sucursal",
    "Ventas del bar por mes",
    "Las ventas crecieron notablemente",
    "Listar productos sin código",
    "",
  ])("«%s» no pide ninguna vista", (question) => {
    expect(requestedView(question)).toBeNull();
  });

  it("con varias, gana la más cercana a la palabra de gráfico", () => {
    expect(requestedView("Ventas por área en un gráfico de barras")).toBe("bar");
    expect(requestedView("Ventas en línea en un gráfico circular")).toBe("pie");
    expect(requestedView("Ventas por línea de producto en un gráfico de torta")).toBe("pie");
  });
});
