import { MarkerType, type Edge, type Node } from "@xyflow/react";
import type { SqlDiagram } from "./types";

export const TABLE_WIDTH = 270;
/** Espacio entre dos tablas para la etiqueta del JOIN. */
export const GAP = 150;
const FLOW_GAP = 48;
/** Ancho de las tarjetas de pasos y de resultado. */
export const STEP_WIDTH = 230;

/**
 * Nodos y aristas del diagrama: las tablas en fila, en el orden de la consulta; cada JOIN sale de
 * la columna exacta de una tabla y llega a la de la otra; después, los pasos y el resultado.
 */
export function buildDiagram(diagram: SqlDiagram): { nodes: Node[]; edges: Edge[] } {
  const joinedBy = new Map<string, string[]>();
  for (const join of diagram.joins ?? []) {
    if (join.left_column) joinedBy.set(join.left_ref, [...(joinedBy.get(join.left_ref) ?? []), join.left_column]);
    if (join.right_column)
      joinedBy.set(join.right_ref, [...(joinedBy.get(join.right_ref) ?? []), join.right_column]);
  }
  const step = TABLE_WIDTH + GAP;
  const nodes: Node[] = diagram.tables.map((table, index) => ({
    id: `t:${table.ref}`,
    type: "table",
    position: { x: index * step, y: 0 },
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

  let x = (diagram.tables.length - 1) * step + TABLE_WIDTH + FLOW_GAP;
  let previous = `t:${diagram.tables[diagram.tables.length - 1]?.ref}`;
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

