import { describe, expect, it } from "vitest";
import { buildDiagram, TABLE_WIDTH, tableHeight } from "../sqlDiagramLayout";
import type { SqlDiagram } from "../types";

const diagram: SqlDiagram = {
  tables: [
    {
      ref: "ventas_mensuales",
      name: "ventas_mensuales",
      columns: [
        { name: "sucursal_id", key: true, uses: ["join"] },
        { name: "total_ventas", uses: ["aggregate"], aggregate: "SUM", alias: "ventas_netas" },
      ],
      other_columns: 3,
    },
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
  group_by: ["sucursales.nombre"],
  limit: 1000,
  outputs: [{ name: "ventas_netas", expression: "SUM(ventas_mensuales.total_ventas)" }],
};

describe("buildDiagram", () => {
  it("la línea del JOIN sale de la columna exacta y llega a la otra", () => {
    const { edges } = buildDiagram(diagram);
    const join = edges.find((e) => e.type === "join");
    expect(join).toMatchObject({
      source: "t:ventas_mensuales",
      sourceHandle: "sucursal_id:r",
      target: "t:sucursales",
      targetHandle: "id:l",
      data: { kind: "INNER", condition: "sucursales.id = ventas_mensuales.sucursal_id" },
    });
  });

  it("marca las columnas unidas de cada tabla", () => {
    const { nodes } = buildDiagram(diagram);
    expect(nodes.find((n) => n.id === "t:ventas_mensuales")?.data.joined).toEqual(["sucursal_id"]);
    expect(nodes.find((n) => n.id === "t:sucursales")?.data.joined).toEqual(["id"]);
  });

  it("después de las tablas van los pasos y el resultado, en fila y sin encimarse", () => {
    const { nodes, edges } = buildDiagram(diagram);
    expect(nodes.map((n) => n.id)).toEqual(["t:ventas_mensuales", "t:sucursales", "steps", "result"]);
    const xs = nodes.map((n) => n.position.x);
    xs.slice(1).forEach((x, i) => expect(x - xs[i]).toBeGreaterThanOrEqual(TABLE_WIDTH));
    expect(edges.filter((e) => e.type !== "join").map((e) => [e.source, e.target])).toEqual([
      ["t:sucursales", "steps"],
      ["steps", "result"],
    ]);
  });

  it("sin filtros, agrupación, orden ni límite, la última tabla va directo al resultado", () => {
    const { nodes } = buildDiagram({ ...diagram, group_by: [], limit: null });
    expect(nodes.map((n) => n.id)).not.toContain("steps");
  });
});

describe("buildDiagram con una tabla unida dos veces", () => {
  it("cada alias es una caja y cada JOIN llega a la suya", () => {
    const { nodes, edges } = buildDiagram({
      tables: [
        { ref: "f", name: "facturas", columns: [{ name: "sucursal_id", key: true }] },
        { ref: "s", name: "sucursales", alias: "s", columns: [{ name: "id", key: true }] },
        { ref: "su", name: "sucursales", alias: "su", columns: [{ name: "id", key: true }] },
      ],
      joins: [
        { kind: "INNER", left_ref: "f", left_column: "sucursal_id", right_ref: "s", right_column: "id", condition: "f.sucursal_id = s.id" },
        { kind: "INNER", left_ref: "f", left_column: "sucursal_id", right_ref: "su", right_column: "id", condition: "f.sucursal_id = su.id" },
      ],
    });
    expect(nodes.map((n) => n.id)).toEqual(["t:f", "t:s", "t:su"]);
    expect(edges.filter((e) => e.type === "join").map((e) => e.target)).toEqual(["t:s", "t:su"]);
  });
});

describe("buildDiagram con muchas tablas", () => {
  const refs = ["garantias", "sucursales", "ciudades", "regiones", "detalle", "productos", "proveedores", "catalogo"];
  const pairs = [
    ["garantias", "sucursales"],
    ["sucursales", "ciudades"],
    ["ciudades", "regiones"],
    ["garantias", "detalle"],
    ["detalle", "productos"],
    ["productos", "proveedores"],
    ["productos", "catalogo"],
  ];
  const large: SqlDiagram = {
    tables: refs.map((ref) => ({ ref, name: ref, columns: [{ name: "id", key: true, uses: ["join"] }] })),
    joins: pairs.map(([left, right]) => ({
      kind: "INNER",
      left_ref: left,
      left_column: "id",
      right_ref: right,
      right_column: "id",
      condition: `${left}.id = ${right}.id`,
    })),
    limit: 1000,
  };

  it("usa una columna por nivel de unión y no una sola fila", () => {
    const tables = buildDiagram(large).nodes.filter((n) => n.type === "table");
    expect(new Set(tables.map((n) => n.position.x)).size).toBe(4);
    const x = (ref: string) => tables.find((n) => n.id === `t:${ref}`)!.position.x;
    for (const [left, right] of pairs) expect(x(right)).toBeGreaterThan(x(left));
  });

  it("las tablas de una misma columna no se enciman", () => {
    const tables = buildDiagram(large).nodes.filter((n) => n.type === "table");
    for (const a of tables)
      for (const b of tables)
        if (a !== b && a.position.x === b.position.x && a.position.y <= b.position.y)
          expect(b.position.y - a.position.y).toBeGreaterThan(tableHeight(large.tables[0]));
  });
});
