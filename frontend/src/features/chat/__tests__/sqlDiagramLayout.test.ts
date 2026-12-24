import { describe, expect, it } from "vitest";
import { buildDiagram as buildMeasured, joinedColumns } from "../sqlDiagramLayout";
import type { SqlDiagram } from "../types";

/** Antes de medir ninguna tarjeta y sin mover nada. */
const buildDiagram = (diagram: SqlDiagram) => buildMeasured(diagram, {}, {});
const isJoin = ({ id }: { id: string }) => id.startsWith("j:");
const isTable = ({ id }: { id: string }) => id.startsWith("t:");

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
    const { nodes, edges } = buildDiagram(diagram);
    expect(edges.find(isJoin)).toMatchObject({
      source: { nodeId: "t:ventas_mensuales", portId: "sucursal_id:r" },
      target: { nodeId: "t:sucursales", portId: "id:l" },
      labels: [{ text: "INNER JOIN ON sucursales.id = ventas_mensuales.sucursal_id" }],
    });
    // Cada extremo existe en su tabla: si no, WarUI no sabría de dónde sacar la línea.
    for (const { source, target } of edges)
      for (const { nodeId, portId } of [source, target])
        expect(nodes.find((n) => n.id === nodeId)?.ports?.map((port) => port.id)).toContain(portId);
  });

  it("marca las columnas unidas de cada tabla", () => {
    const joined = joinedColumns(diagram);
    expect(joined.get("ventas_mensuales")).toEqual(["sucursal_id"]);
    expect(joined.get("sucursales")).toEqual(["id"]);
  });

  it("después de las tablas van los pasos y el resultado, en fila y sin encimarse", () => {
    const { nodes, edges } = buildDiagram(diagram);
    expect(nodes.map((n) => n.id)).toEqual(["t:ventas_mensuales", "t:sucursales", "steps", "result"]);
    nodes.slice(1).forEach(({ x }, i) => expect(x - nodes[i]!.x).toBeGreaterThan(nodes[i]!.width));
    expect(edges.filter((e) => !isJoin(e)).map((e) => [e.source.nodeId, e.target.nodeId])).toEqual([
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
    expect(edges.filter(isJoin).map((e) => e.target.nodeId)).toEqual(["t:s", "t:su"]);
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
    const tables = buildDiagram(large).nodes.filter(isTable);
    expect(new Set(tables.map((n) => n.x)).size).toBe(4);
    const x = (ref: string) => tables.find((n) => n.id === `t:${ref}`)!.x;
    for (const [left, right] of pairs) expect(x(right)).toBeGreaterThan(x(left));
  });

  it("las tablas de una misma columna no se enciman", () => {
    const tables = buildDiagram(large).nodes.filter(isTable);
    for (const a of tables)
      for (const b of tables)
        if (a !== b && a.x === b.x && a.y <= b.y)
          expect(b.y - a.y).toBeGreaterThan(a.height);
  });
});

describe("buildDiagram con tarjetas ya dibujadas", () => {
  const [first] = diagram.tables;
  const id = `t:${first!.ref}`;

  it("usa el alto y la fila medidos en pantalla", () => {
    const { nodes } = buildMeasured(diagram, { [id]: { height: 300, rows: { sucursal_id: 77 } } }, {});
    const node = nodes.find((n) => n.id === id)!;
    expect(node.height).toBeGreaterThanOrEqual(300);
    expect(node.ports?.find((port) => port.id === "sucursal_id:r")?.y).toBe(80);
  });

  it("deja cada tabla donde la persona la soltó", () => {
    const { nodes } = buildMeasured(diagram, {}, { [id]: { x: 12, y: 340 } });
    expect(nodes.find((n) => n.id === id)).toMatchObject({ x: 12, y: 340 });
    expect(nodes.find((n) => n.id === "t:sucursales")).toMatchObject({ y: 0 });
  });
});
