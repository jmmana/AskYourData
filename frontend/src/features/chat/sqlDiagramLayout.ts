import { MarkerType, type Edge, type Node } from "@xyflow/react";
import type { DiagramTable, SqlDiagram } from "./types";

export const TABLE_WIDTH = 270;
/** Espacio entre dos tablas para la etiqueta del JOIN. */
export const GAP = 150;
const FLOW_GAP = 48;
/** Ancho de las tarjetas de pasos y de resultado. */
export const STEP_WIDTH = 230;

const ROW_GAP = 40;

/** Alto aproximado de la tarjeta de una tabla: basta para apilarlas sin que se encimen. */
export function tableHeight(table: DiagramTable): number {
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
function placeTables(diagram: SqlDiagram): { positions: { x: number; y: number }[]; last: number } {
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
    nextY.set(level[index], y + tableHeight(table) + ROW_GAP);
    return { x: level[index] * (TABLE_WIDTH + GAP), y };
  });
  // La primera de la última columna: su línea hacia los pasos no cruza otra tabla.
  return { positions, last: level.indexOf(Math.max(...level)) };
}

/**
 * Nodos y aristas del diagrama: las tablas por niveles, según sus uniones; cada JOIN sale de la
 * columna exacta de una tabla y llega a la de la otra; después, los pasos y el resultado.
 */
export function buildDiagram(diagram: SqlDiagram): { nodes: Node[]; edges: Edge[] } {
  const joinedBy = new Map<string, string[]>();
  for (const join of diagram.joins ?? []) {
    if (join.left_column) joinedBy.set(join.left_ref, [...(joinedBy.get(join.left_ref) ?? []), join.left_column]);
    if (join.right_column)
      joinedBy.set(join.right_ref, [...(joinedBy.get(join.right_ref) ?? []), join.right_column]);
  }
  const { positions, last } = placeTables(diagram);
  const nodes: Node[] = diagram.tables.map((table, index) => ({
    id: `t:${table.ref}`,
    type: "table",
    position: positions[index],
    data: { table, joined: joinedBy.get(table.ref) ?? [] },
  }));
  const edges: Edge[] = (diagram.joins ?? []).map((join, index) => ({
    id: `j:${index}`,
    type: "join",
    source: `t:${join.left_ref}`,
    sourceHandle: join.left_column ? `${join.left_column}:r` : "t:r",
    target: `t:${join.right_ref}`,
    targetHandle: join.right_column ? `${join.right_column}:l` : "t:l",
    markerEnd: { type: MarkerType.ArrowClosed, color: "var(--primary)" },
    data: { kind: join.kind, condition: join.condition },
  }));

  let x = (positions[last]?.x ?? 0) + TABLE_WIDTH + FLOW_GAP;
  let previous = `t:${diagram.tables[last]?.ref}`;
  let previousHandle = "t:r";
  const flow = { stroke: "var(--muted-foreground)", strokeDasharray: "5 4" };
  const hasSteps =
    (diagram.filters ?? []).length > 0 ||
    (diagram.group_by ?? []).length > 0 ||
    (diagram.order_by ?? []).length > 0 ||
    diagram.limit != null;
  if (hasSteps) {
    nodes.push({ id: "steps", type: "steps", position: { x, y: 0 }, data: { diagram } });
    edges.push({
      id: "f:steps",
      source: previous,
      sourceHandle: previousHandle,
      target: "steps",
      targetHandle: "in",
      style: flow,
      markerEnd: { type: MarkerType.ArrowClosed },
    });
    previous = "steps";
    previousHandle = "out";
    x += STEP_WIDTH + FLOW_GAP;
  }
  if ((diagram.outputs ?? []).length > 0) {
    nodes.push({ id: "result", type: "result", position: { x, y: 0 }, data: { diagram } });
    edges.push({
      id: "f:result",
      source: previous,
      sourceHandle: previousHandle,
      target: "result",
      targetHandle: "in",
      style: flow,
      markerEnd: { type: MarkerType.ArrowClosed },
    });
  }
  return { nodes, edges };
}

