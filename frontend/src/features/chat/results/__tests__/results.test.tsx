import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { findChart } from "@/test/findChart";
import type { ResultData } from "../../types";
import { buildChartData, pieSlices } from "../chartData";
import { toCsv } from "../csv";
import { formatNumber, variation } from "../format";
import { RechartsChart } from "../RechartsChart";
import { ResultView } from "../ResultView";
import { detectShape, selectView } from "../shape";
import { sortRows } from "../sort";

function result(columns: string[], rows: unknown[][], truncated = false): ResultData {
  return { columns, rows, row_count: rows.length, truncated, elapsed_ms: 1 };
}

describe("selectView", () => {
  it("valor único (también como texto decimal) → tarjeta KPI", () => {
    expect(selectView(result(["ventas_netas"], [["482315000.00"]]))).toBe("kpi");
  });

  it("valor + período anterior en una fila → tarjeta KPI", () => {
    expect(selectView(result(["ventas", "ventas_anterior"], [[10, 8]]))).toBe("kpi");
  });

  it("tiempo + medida → línea", () => {
    const r = result(["mes", "ventas"], [["2026-01-01", 1], ["2026-02-01", 2]]);
    expect(selectView(r)).toBe("line");
  });

  it("tiempo constante + categoría + medida → barras", () => {
    const r = result(
      ["periodo", "sucursal", "ventas"],
      [["2026-11-01", "Norte", 1], ["2026-11-01", "Sur", 2]],
    );
    expect(selectView(r)).toBe("bar");
    expect(detectShape(r).constants).toEqual([{ index: 0, value: "2026-11-01" }]);
  });

  it("tiempo con varios valores + medida → línea", () => {
    const r = result(["mes", "ventas"], [["2026-01-01", 1], ["2026-02-01", 2], ["2026-03-01", 3]]);
    expect(selectView(r)).toBe("line");
    expect(detectShape(r).timeAxis).toBe(true);
  });

  it("categoría + medida → barras", () => {
    const r = result(["sucursal", "ventas"], [["Norte", 1], ["Sur", 2]]);
    expect(selectView(r)).toBe("bar");
  });

  it("sin medida, sin filas o con demasiadas categorías → tabla", () => {
    expect(selectView(result(["a", "b"], [["x", "y"], ["z", "w"]]))).toBe("table");
    expect(selectView(result(["a"], []))).toBe("table");
    const many = Array.from({ length: 31 }, (_, i) => [`c${i}`, i]);
    expect(selectView(result(["c", "v"], many))).toBe("table");
  });

  it("una fila con una columna de tiempo y una medida → tarjeta KPI", () => {
    expect(selectView(result(["periodo", "valor"], [["2026-11-01", 37482545093]]))).toBe("kpi");
  });

  it("una fila con varias columnas sin comparación → tabla", () => {
    expect(selectView(result(["a", "b"], [[1, 2]]))).toBe("table");
  });

  it("dos o más dimensiones → tabla, con los gráficos aún disponibles", () => {
    const r = result(
      ["nombre", "canal", "total"],
      [["Bogotá Andino", "MAYORISTA", "50198644169.00"], ["Bogotá Andino", "TIENDA", "24807596135.00"]],
    );
    expect(selectView(r)).toBe("table");
    expect(detectShape(r).available).toEqual(["bar", "pie", "line", "area", "table"]);

    const overTime = result(
      ["mes", "canal", "ventas"],
      [["2026-01-01", "TIENDA", 1], ["2026-01-01", "WEB", 2], ["2026-02-01", "TIENDA", 3]],
    );
    expect(selectView(overTime)).toBe("table");
    expect(detectShape(overTime).available).toContain("line");
  });
});

describe("ResultView con tiempo constante", () => {
  it("muestra el período como contexto y dibuja barras", async () => {
    render(
      <ResultView
        result={result(
          ["periodo", "sucursal", "ventas"],
          [["2026-11-01", "Norte", 1], ["2026-11-01", "Sur", 2]],
        )}
      />,
    );
    expect(screen.getByText("periodo: 2026-11-01")).toBeInTheDocument();
    expect(await findChart(/barras/)).toBeInTheDocument();
  });
});

describe("utilidades", () => {
  it("formatNumber usa Intl con moneda", () => {
    expect(formatNumber(1234.5, { locale: "en-US", currency: "USD" })).toBe("$1,234.50");
  });

  it("variation calcula dirección y razón; null sin base", () => {
    expect(variation(110, 100)).toEqual({ direction: "up", ratio: 0.1 });
    expect(variation(50, 100)?.direction).toBe("down");
    expect(variation(5, 0)).toBeNull();
  });

  it("toCsv escapa comillas, comas y fórmulas", () => {
    const csv = toCsv({ columns: ["a", "b"], rows: [['x,"y"', "=SUM(A1)"], [1, null]] });
    expect(csv).toBe('a,b\r\n"x,""y""",\'=SUM(A1)\r\n1,\r\n');
  });

  it("sortRows ordena números como números y deja nulos al final", () => {
    const rows = [[10], [2], [null], [30]];
    expect(sortRows(rows, 0, "asc").map((r) => r[0])).toEqual([2, 10, 30, null]);
    expect(sortRows(rows, 0, "desc").map((r) => r[0])).toEqual([30, 10, 2, null]);
  });
});

describe("ResultView", () => {
  it.each([
    ["currency", "USD", "$450.00"],
    ["percent", null, "450\u00a0%"],
    ["integer", null, "450"],
    [undefined, undefined, "450"],
  ] as const)("con formato %s y moneda %s muestra %s", (format, currency, text) => {
    render(<ResultView result={{ ...result(["valor"], [[450]]), format, currency, locale: "en-US" }} />);
    expect(screen.getByText(text, { normalizer: (value) => value })).toBeInTheDocument();
  });

  it("muestra la tarjeta con etiqueta, período y variación con flecha y texto", () => {
    render(
      <ResultView
        result={result(["ventas", "ventas_anterior"], [[110, 100]])}
        sql={{
          sql: "",
          dialect: "sqlite",
          origin: "catalog",
          filters_applied: [],
          period: { label: "noviembre", start: "2026-11-01", end_exclusive: "2026-12-01" },
        }}
        metricLabels={{ ventas: "Ventas netas" }}
        locale="en-US"
      />,
    );
    expect(screen.getByText("Ventas netas · noviembre")).toBeInTheDocument();
    expect(screen.getByText("110")).toBeInTheDocument();
    expect(screen.getByText(/Subió 10%/)).toBeInTheDocument();
  });

  it("la tarjeta usa la etiqueta de la métrica del evento aunque la columna sea «valor»", () => {
    const sql = {
      sql: "",
      dialect: "sqlite",
      origin: "catalog" as const,
      filters_applied: [],
      period: { label: "noviembre", start: "2026-11-01", end_exclusive: "2026-12-01" },
    };
    const { rerender } = render(
      <ResultView
        result={result(["valor"], [[110]])}
        sql={{ ...sql, metric: "ventas_netas" }}
        metricLabels={{ ventas_netas: "Ventas netas" }}
        locale="en-US"
      />,
    );
    expect(screen.getByText("Ventas netas · noviembre")).toBeInTheDocument();
    rerender(
      <ResultView
        result={result(["valor"], [[110]])}
        sql={sql}
        metricLabels={{ ventas_netas: "Ventas netas" }}
        locale="en-US"
      />,
    );
    expect(screen.getByText("valor · noviembre")).toBeInTheDocument();
  });

  it("permite cambiar a tabla, ordenar y avisa del recorte", async () => {
    const user = userEvent.setup();
    render(
      <ResultView
        result={result(["sucursal", "ventas"], [["Norte", 5], ["Sur", 20]], true)}
        locale="en-US"
      />,
    );
    expect(await findChart(/barras/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Tabla" }));
    const header = screen.getByRole("columnheader", { name: /ventas/ });
    expect(header).toHaveAttribute("aria-sort", "none");
    await user.click(screen.getByRole("button", { name: /ventas/ }));
    await user.click(screen.getByRole("button", { name: /ventas/ }));
    expect(header).toHaveAttribute("aria-sort", "descending");
    expect(screen.getAllByRole("row")[1]).toHaveTextContent("Sur");
    expect(screen.getByText(/el límite de esta fuente/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Exportar CSV/ })).toBeInTheDocument();
  });

  it("sin formato en el modelo (locale null) avisa el límite sin romper la vista", () => {
    render(
      <ResultView
        result={result(["nombre"], [["Ana"], ["Luis"]], true)}
        locale={null as unknown as string}
      />,
    );
    expect(screen.getByText(/Se muestran 2 filas, el límite de esta fuente/)).toBeInTheDocument();
  });

  it("respeta preferred_view para gráfico circular y de área", async () => {
    const { rerender } = render(
      <ResultView
        result={{
          ...result(["categoria", "ventas"], [["Audio", 50], ["Celulares", 120]]),
          preferred_view: "pie",
        }}
        locale="en-US"
      />,
    );
    expect(await findChart(/torta/)).toBeInTheDocument();

    rerender(
      <ResultView
        result={{
          ...result(["mes", "ventas"], [["2026-01-01", 10], ["2026-02-01", 20]]),
          preferred_view: "area",
        }}
        locale="en-US"
      />,
    );
    expect(await findChart(/área/)).toBeInTheDocument();
  });

  it("hacer clic en una fila de la tabla abre el modal con la grilla completa y permite buscar", async () => {
    const user = userEvent.setup();
    render(
      <ResultView
        result={{
          ...result(
            ["sucursal", "ventas"],
            [
              ["Bogotá Andino", 300],
              ["Cali Chipichape", 150],
            ],
          ),
          preferred_view: "table",
        }}
        locale="en-US"
      />,
    );
    await user.click(screen.getByText("Bogotá Andino"));
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("Explorador completo de datos")).toBeInTheDocument();
    const search = screen.getByLabelText("Buscar en todas las columnas…");
    await user.type(search, "Chipichape");
    expect(screen.getByText("Mostrando 1 de 2 filas")).toBeInTheDocument();
  });

  it("en vista KPI con registros detalle permite abrir la grilla modal", async () => {
    const user = userEvent.setup();
    render(
      <ResultView
        result={{
          ...result(["ventas_netas"], [[450]]),
          detail_columns: ["numero", "sucursal", "total"],
          detail_rows: [
            ["FV-0001", "Bogotá Andino", 250],
            ["FV-0002", "Medellín El Tesoro", 200],
          ],
          detail_row_count: 2,
        }}
        locale="en-US"
      />,
    );
    await user.click(screen.getByRole("button", { name: /Ver tabla de datos \(2\)/ }));
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("FV-0001")).toBeInTheDocument();
  });
});

describe("ResultView: vista pedida en la pregunta", () => {
  const byStore = result(["sucursal", "ventas"], [["Norte", 5], ["Sur", 20]]);

  it("empieza en la vista pedida y deja cambiarla", async () => {
    const user = userEvent.setup();
    render(<ResultView result={byStore} requestedView="table" locale="en-US" />);
    expect(screen.getByRole("table")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Tabla" })).toHaveAttribute("aria-pressed", "true");
    await user.click(screen.getByRole("button", { name: "Barras" }));
    expect(await findChart(/barras/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("preferred_view del servidor gana a la vista pedida", async () => {
    render(
      <ResultView result={{ ...byStore, preferred_view: "pie" }} requestedView="table" locale="en-US" />,
    );
    expect(await findChart(/torta/)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("ignora una vista pedida que el resultado no admite", () => {
    render(<ResultView result={result(["ventas"], [[450]])} requestedView="pie" locale="en-US" />);
    expect(screen.getByRole("button", { name: "Tarjeta" })).toHaveAttribute("aria-pressed", "true");
  });

  it("con dos dimensiones empieza en la tabla y el gráfico sigue a mano", async () => {
    const user = userEvent.setup();
    render(
      <ResultView
        result={result(
          ["nombre", "canal", "total"],
          [["Bogotá Andino", "MAYORISTA", 50], ["Bogotá Andino", "TIENDA", 24], ["Cali", "TIENDA", 9]],
        )}
        locale="en-US"
      />,
    );
    expect(screen.getByRole("table")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Barras" }));
    expect(await findChart(/barras/)).toBeInTheDocument();
  });
});

describe("barras apiladas", () => {
  const multi = result(
    ["sucursal", "ventas", "costos"],
    [["Norte", 10, 4], ["Sur", 20, 8]],
  );

  it("solo se ofrecen con dos o más medidas", () => {
    expect(detectShape(multi).available).toEqual(["bar", "stacked", "pie", "line", "area", "table"]);
    expect(detectShape(result(["sucursal", "ventas"], [["Norte", 1], ["Sur", 2]])).available).not.toContain(
      "stacked",
    );
  });

  it("dibuja el gráfico apilado y conserva la tabla equivalente", async () => {
    render(<ResultView result={multi} />);
    await userEvent.click(screen.getByRole("button", { name: /Apiladas/ }));
    expect(await findChart(/barras apiladas/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Tabla/ })).toBeInTheDocument();
  });
});

describe("datos del gráfico", () => {
  const options = { locale: "en-US", currency: null };

  it("ordena categorías, numera las repetidas y admite columnas llamadas «label» o iguales", () => {
    const r = result(["label", "ventas", "ventas"], [["Norte", null, 1], ["Sur", "5.5", 2], ["Sur", 9, 3]]);
    const chart = buildChartData({ result: r, shape: detectShape(r), kind: "bar", ...options });
    expect(chart.points).toEqual([
      { label: "Sur", m0: 9, m1: 3 },
      { label: "Sur (2)", m0: 5.5, m1: 2 },
      { label: "Norte", m0: null, m1: 1 },
    ]);
    expect(chart.measures.map((m) => m.name)).toEqual(["ventas", "ventas"]);
    expect(chart.title).toBe("Gráfico de barras de ventas, ventas por label");
  });

  it("la torta usa solo la primera medida y descarta lo que no es positivo", () => {
    const r = result(["sucursal", "ventas", "costos"], [["Norte", 10, 4], ["Sur", -2, 8], ["Este", 0, 1]]);
    const chart = buildChartData({ result: r, shape: detectShape(r), kind: "pie", ...options });
    expect(pieSlices(chart)).toEqual([{ name: "Norte", value: 10 }]);
    expect(chart.title).toBe("Gráfico de torta de ventas por sucursal");
  });

  it("el adaptador de recharts (chat embebido) conserva su nombre accesible", () => {
    const r = result(["sucursal", "ventas"], [["Norte", 10], ["Sur", 20]]);
    render(<RechartsChart result={r} shape={detectShape(r)} kind="bar" {...options} />);
    expect(screen.getByRole("img", { name: "Gráfico de barras de ventas por sucursal" })).toBeInTheDocument();
  });
});
