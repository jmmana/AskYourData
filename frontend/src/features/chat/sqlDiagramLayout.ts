import type { DiagramConnector, DiagramNode, DiagramPoint } from "@warlockcode/warui-core";
import { CARD_NODE_STYLE } from "@/components/cardNodeStyle";
import type { DiagramTable, SqlDiagram } from "./types";

const TABLE_WIDTH = 270;
/** Espacio entre dos tablas para la etiqueta del JOIN. */
const GAP = 150;
const FLOW_GAP = 48;
/** Ancho de las tarjetas de pasos y de resultado. */
const STEP_WIDTH = 230;
const ROW_GAP = 40;
/** Aire que `war-diagram` deja entre el nodo y la tarjeta. */
const INSET = 3;
/** Altura de la cabecera: de ahí sale una línea sin columna conocida. */
const HEADER_CENTER = 20;

/** Tamaño de una tarjeta ya dibujada y altura del centro de cada columna. */
export interface CardSize {
  height: number;
  rows: Record<string, number>;
}

/** Alto aproximado de la tarjeta de una tabla: basta para apilarlas sin que se encimen. */
function tableHeight(table: DiagramTable): number {
  const columns = (table.columns ?? []).reduce((sum, column) => {
    const chips = (column.uses ?? []).filter((use) => use !== "aggregate" && use !== "select");
    const hasChips = Boolean(column.aggregate || column.alias || chips.length > 0);
    // Las etiquetas de una columna pueden ocupar dos renglones.
    return sum + 30 + (hasChips ? (chips.length > 2 || column.alias ? 48 : 26) : 0);
  }, 0);
  return 38 + columns + ((table.other_columns ?? 0) > 0 ? 30 : 0);
}

/**
 * Posición de cada tabla: a la derecha de aquella a la que se une. Las que se unen a la misma van
 * una debajo de otra, así una consulta de muchas tablas no queda en una sola fila diminuta.
 */
function placeTables(
  diagram: SqlDiagram,
  heightOf: (table: DiagramTable) => number,
): { positions: { x: number; y: number }[]; last: number } {
  const refs = new Map(diagram.tables.map((table, index) => [table.ref, index]));
  const level = diagram.tables.map(() => 0);
  const placed = new Set([0]);
  diagram.tables.forEach((table, index) => {
    if (index === 0) return;
    const parents = (diagram.joins ?? [])
      .filter((join) => join.right_ref === table.ref)
      .map((join) => refs.get(join.left_ref))
      .filter((parent): parent is number => parent !== undefined && placed.has(parent));
    // Sin una unión conocida (CROSS JOIN, subconsulta) va después de la anterior, como en el SQL.
    level[index] = Math.max(...(parents.length > 0 ? parents : [index - 1]).map((p) => level[p])) + 1;
    placed.add(index);
  });
  const nextY = new Map<number, number>();
  const positions = diagram.tables.map((table, index) => {
    const y = nextY.get(level[index]) ?? 0;
    nextY.set(level[index], y + heightOf(table) + ROW_GAP);
    return { x: level[index] * (TABLE_WIDTH + GAP), y };
  });
  // La primera de la última columna: su línea hacia los pasos no cruza otra tabla.
  return { positions, last: level.indexOf(Math.max(...level)) };
}

/** Columnas de cada tabla que participan en algún JOIN. */
export function joinedColumns(diagram: SqlDiagram): Map<string, string[]> {
  const joined = new Map<string, string[]>();
  for (const join of diagram.joins ?? [])
    for (const [ref, column] of [
      [join.left_ref, join.left_column],
      [join.right_ref, join.right_column],
    ] as const)
      if (column) joined.set(ref, [...(joined.get(ref) ?? []), column]);
  return joined;
}

const hasSteps = ({ filters, group_by, order_by, limit }: SqlDiagram) =>
  Boolean(filters?.length || group_by?.length || order_by?.length || limit != null);

/**
 * Nodos y líneas del diagrama: las tablas por niveles, según sus uniones; cada JOIN sale de la
 * columna exacta de una tabla y llega a la de la otra; después, los pasos y el resultado.
 */
export function buildDiagram(
  diagram: SqlDiagram,
  sizes: Record<string, CardSize>,
  moved: Record<string, DiagramPoint>,
): { nodes: DiagramNode[]; edges: DiagramConnector[] } {
  const heightOf = (id: string, estimate: number) => (sizes[id]?.height || estimate) + 2 * INSET;
  const { positions, last } = placeTables(diagram, (table) =>
    heightOf(`t:${table.ref}`, tableHeight(table)),
  );
  const joined = joinedColumns(diagram);

  const createNode = (
    id: string,
    at: DiagramPoint,
    width: number,
    estimate: number,
    columns: string[] = [],
  ): DiagramNode => ({
    id,
    type: "card",
    ...(moved[id] ?? at),
    width,
    height: heightOf(id, estimate),
    style: CARD_NODE_STYLE,
    data: { label: id },
    ports: [undefined, ...new Set(columns)].flatMap((column) => {
      const row = column === undefined ? undefined : sizes[id]?.rows[column];
      const y = (row ?? HEADER_CENTER) + INSET;
      return [
        { id: `${column ?? ""}:l`, x: 0, y },
        { id: `${column ?? ""}:r`, x: width, y },
      ];
    }),
  });
  const nodes = diagram.tables.map((table, index) => ({
    ...createNode(
      `t:${table.ref}`,
      positions[index]!,
      TABLE_WIDTH,
      tableHeight(table),
      joined.get(table.ref),
    ),
    data: { label: table.name },
  }));
  const edges: DiagramConnector[] = (diagram.joins ?? []).map((join, index) => ({
    id: `j:${index}`,
    type: "bezier",
    source: { nodeId: `t:${join.left_ref}`, portId: `${join.left_column ?? ""}:r` },
    target: { nodeId: `t:${join.right_ref}`, portId: `${join.right_column ?? ""}:l` },
    labels: [{ text: `${join.kind} JOIN ON ${join.condition}` }],
    style: { stroke: "var(--primary)", strokeWidth: 2 },
    targetDecorator: "arrow",
  }));

  // Los pasos y el resultado siguen a la última tabla, unidos por una línea de puntos.
  let x = (positions[last]?.x ?? 0) + TABLE_WIDTH + FLOW_GAP;
  let previous = `t:${diagram.tables[last]?.ref}`;
  for (const [id, wanted, width] of [
    ["steps", hasSteps(diagram), STEP_WIDTH],
    ["result", (diagram.outputs ?? []).length > 0, STEP_WIDTH - 20],
  ] as const) {
    if (!wanted) continue;
    nodes.push({ ...createNode(id, { x, y: 0 }, width, 200), data: { label: id } });
    edges.push({
      id: `f:${id}`,
      type: "bezier",
      source: { nodeId: previous, portId: ":r" },
      target: { nodeId: id, portId: ":l" },
      style: { stroke: "var(--muted-foreground)", strokeWidth: 1.5, dash: "dashed" },
      targetDecorator: "arrow",
    });
    previous = id;
    x += width + FLOW_GAP;
  }
  return { nodes, edges };
}
