import type { WarDiagram } from "@warlockcode/warui";
import { describe, expect, it } from "vitest";
import { resolveTableThemeMap } from "@/lib/schemaColors";
import { buildCards, buildNodes } from "./buildCards";
import { buildSchemaEdges } from "./buildEdges";
import { toExportItems } from "./exportItems";
import { perimeterPoint, projectToPerimeter } from "./perimeter";

const column = (name: string) => ({ name, type: "integer", role: "id" });
const tables = [
  { name: "pedidos", primary_key: ["id"], columns: [column("id"), column("cliente_id")] },
  { name: "pagos", primary_key: ["id"], columns: [column("id"), column("cliente_id")] },
  { name: "clientes", primary_key: ["id"], columns: [column("id"), column("nombre")] },
];
const relationships = [
  { from: "pedidos.cliente_id", to: "clientes.id" },
  { from: "pagos.cliente_id", to: "clientes.id" },
];

function build(layout: Parameters<typeof buildSchemaEdges>[0]["layout"] = {}) {
  const cards = buildCards({
    tables,
    relationships,
    tableAccentMap: resolveTableThemeMap(tables, relationships),
    expanded: new Set(),
    search: "",
    selectedTable: null,
    selectedColumn: null,
    isDark: false,
  });
  const selection = { table: null, edgeId: null };
  return { cards, ...buildSchemaEdges({ cards, relationships, selection, animate: false, layout }) };
}

describe("extremos de una línea", () => {
  const rect = { x: 100, y: 100, width: 288, height: 200 };

  it("se proyectan en el borde más cercano al cursor", () => {
    const top = projectToPerimeter({ x: 244, y: 92 }, rect);
    expect(top).toEqual({ side: "top", ratio: 0.5 });
    expect(perimeterPoint(rect, top.side, top.ratio)).toEqual({ x: 144, y: 0 });

    const right = projectToPerimeter({ x: 396, y: 260 }, rect);
    expect(right).toEqual({ side: "right", ratio: 0.8 });
    expect(perimeterPoint(rect, right.side, right.ratio)).toEqual({ x: 288, y: 160 });
  });

  it("se separan cuando dos líneas llegan a la misma columna", () => {
    const [first, second] = build().ports.get("clientes")!;
    expect(second!.y - first!.y).toBe(14);
  });

  it("van al punto guardado; sin él, WarUI elige el lado que mira a la otra tabla", () => {
    const { edges, ports } = build({
      edgeSides: { "pedidos.cliente_id->clientes.id": { sourceSide: "top", sourceRatio: 0.25 } },
    });
    expect(ports.get("pedidos")![0]).toMatchObject({ x: 72, y: 0 });
    expect(edges[0]!.source.side).toBeUndefined();
    expect(edges[0]!.target.side).toBe("auto");
    expect(edges[1]!.source.side).toBe("auto");
  });
});

describe("imagen exportada", () => {
  it("corre la etiqueta a un lado cuando el punto medio de la línea cae sobre una tabla", () => {
    const { cards, edges, labels, ports } = build();
    const nodes = buildNodes(
      cards,
      { pedidos: { x: 0, y: 0 }, pagos: { x: 500, y: 0 }, clientes: { x: 1000, y: 0 } },
      ports,
    );
    const line = [{ x: 288, y: 60 }, { x: 1000, y: 60 }];
    const host = {
      getConnectorRoute: () => ({
        path: "M288 60L1000 60",
        points: line,
        source: { ...line[0]!, angle: 0 },
        target: { ...line[1]!, angle: 0 },
      }),
    } as unknown as WarDiagram;

    const { x, y } = toExportItems(host, nodes, edges, cards, labels).edges[0]!.labelAt;
    expect(y).toBe(60);
    expect(x < 500 || x > 788).toBe(true);
  });
});
