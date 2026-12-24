import type { DiagramConnector, DiagramEndpoint, DiagramPort } from "@warlockcode/warui-core";
import type { SemanticRelationshipSummary } from "@/features/chat/api";
import { makeRelationKey, type StoredDiagramLayout } from "@/lib/diagramLayout";
import { cardSize, shownColumns } from "./buildCards";
import { rowCenter } from "./cardSize";
import { perimeterPoint } from "./perimeter";
import { parseRef } from "./tablePositions";
import type { EdgeEnd, EdgeLabelData, TableCardData } from "./types";

interface EdgeOptions {
  cards: Map<string, TableCardData>;
  relationships: SemanticRelationshipSummary[];
  selection: { table: string | null; edgeId: string | null };
  animate: boolean;
  layout: Pick<StoredDiagramLayout, "edgeSides" | "edgeWaypoints">;
}

interface SchemaEdges {
  edges: DiagramConnector[];
  labels: Map<string, EdgeLabelData>;
  /** De qué punto de cada tabla sale cada línea. */
  ports: Map<string, DiagramPort[]>;
}

export const edgeIdOf = (rel: SemanticRelationshipSummary, index: number) =>
  `rel-${index}-${rel.from}-${rel.to}`;

/** Separa las líneas que comparten columna, sin salirse de la tarjeta. */
function slotOffset(slot: number, count: number): number {
  return Math.round((slot - (count - 1) / 2) * (count === 2 ? 14 : 10));
}

/** Conexiones del diagrama: de dónde salen, por dónde pasan y cómo se resaltan. */
export function buildSchemaEdges({
  cards,
  relationships,
  selection,
  animate,
  layout: { edgeSides = {}, edgeWaypoints = {} },
}: EdgeOptions): SchemaEdges {
  const result: SchemaEdges = { edges: [], labels: new Map(), ports: new Map() };
  const drawn = relationships
    .map((rel, index) => ({
      rel,
      id: edgeIdOf(rel, index),
      source: parseRef(rel.from),
      target: parseRef(rel.to),
    }))
    .filter(({ source, target }) => cards.has(source.table) && cards.has(target.table));

  const columnEnds = new Map<string, string[]>();
  for (const { id, source, target } of drawn)
    for (const [end, ref] of [["source", source], ["target", target]] as const) {
      const key = `${ref.table}.${ref.column}`;
      columnEnds.set(key, [...(columnEnds.get(key) ?? []), `${id}:${end}`]);
    }

  function attach(id: string, end: EdgeEnd, ref: ReturnType<typeof parseRef>, relKey: string) {
    const card = cards.get(ref.table)!;
    const size = cardSize(card);
    const portId = `${id}:${end}`;
    const side = edgeSides[relKey]?.[`${end}Side`];
    const ratio = edgeSides[relKey]?.[`${end}Ratio`];
    const endpoint: DiagramEndpoint = { nodeId: ref.table, portId };
    let point = { x: end === "source" ? size.width : 0, y: 0 };
    if (side && ratio != null) {
      point = perimeterPoint(size, side, ratio);
    } else {
      endpoint.side = side ?? "auto";
      const mates = columnEnds.get(`${ref.table}.${ref.column}`) ?? [portId];
      const y =
        rowCenter(
          card.columns.findIndex((column) => column.name === ref.column),
          shownColumns(card).length,
          Boolean(card.description),
        ) + slotOffset(mates.indexOf(portId), mates.length);
      point.y = Math.max(14, Math.min(size.height - 14, y));
    }
    result.ports.set(ref.table, [...(result.ports.get(ref.table) ?? []), { id: portId, ...point }]);
    return endpoint;
  }

  for (const { rel, id, source, target } of drawn) {
    const relKey = makeRelationKey(rel);
    const isSelected = selection.edgeId === id;
    const isRelated =
      isSelected || source.table === selection.table || target.table === selection.table;
    const dimmed =
      selection.edgeId !== null ? !isSelected : selection.table !== null && !isRelated;
    const sourceColor = cards.get(source.table)!.accentColor;
    const targetColor = cards.get(target.table)!.accentColor;
    const text =
      source.column && target.column ? `${source.column} → ${target.column}` : (rel.type ?? "");

    result.labels.set(id, { text, sourceColor, targetColor, dimmed, isRelated, isSelected });
    result.edges.push({
      id,
      type: "bezier",
      source: attach(id, "source", source, relKey),
      target: attach(id, "target", target, relKey),
      points: edgeWaypoints[relKey],
      cornerRadius: 16,
      labels: text ? [{ text }] : undefined,
      style: {
        stroke: sourceColor,
        strokeWidth: isSelected ? 3.4 : isRelated ? 3 : 2.2,
        opacity: dimmed ? 0.2 : 1,
      },
      targetDecorator: { shape: "arrow", size: 11, fill: targetColor, stroke: targetColor },
      data: { animated: animate && !dimmed },
    });
  }
  return result;
}
