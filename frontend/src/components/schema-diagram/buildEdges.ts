import { MarkerType } from "@xyflow/react";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import {
  DIAGRAM_MAX_COLLAPSED_COLUMNS,
  DIAGRAM_NODE_WIDTH,
  estimateDiagramNodeHeight,
  resolveAutoEdgeSides,
  type DiagramNodeRect,
} from "@/lib/diagramExport";
import { makeRelationKey, type EdgeSide, type EdgeSidePreference } from "@/lib/diagramLayout";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";
import type {
  DiagramSelection,
  PointMap,
  SchemaEdgeData,
  SchemaFlowEdge,
  Translate,
} from "./types";
import { parseRef } from "./tablePositions";

interface EdgeOptions {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  selection: Pick<DiagramSelection, "table" | "edgeId">;
  animate: boolean;
  isDark: boolean;
  positions: PointMap;
  sideOverrides: Record<string, EdgeSidePreference>;
  waypoints: PointMap;
  t: Translate;
  onSelectEdge: NonNullable<SchemaEdgeData["onSelectEdge"]>;
  onMoveEdge: NonNullable<SchemaEdgeData["onMoveEdge"]>;
  onMoveEdgeEndpoint: NonNullable<SchemaEdgeData["onMoveEdgeEndpoint"]>;
}

interface EdgeDraft {
  rel: SemanticRelationshipSummary;
  idx: number;
  from: { table: string; column: string };
  to: { table: string; column: string };
  edgeId: string;
  relKey: string;
  sourceSide: EdgeSide;
  targetSide: EdgeSide;
  sourceRatio: number | null;
  targetRatio: number | null;
  sourceHandle: string;
  targetHandle: string;
  sourcePortKey: string | null;
  targetPortKey: string | null;
}

/** Conexiones del diagrama: por qué lado salen, por dónde pasan y cómo se resaltan. */
export function buildSchemaEdges({
  tables,
  relationships,
  tableAccentMap,
  selection: { table: activeTable, edgeId: activeEdgeId },
  animate,
  isDark,
  positions,
  sideOverrides,
  waypoints,
  t,
  onSelectEdge,
  onMoveEdge,
  onMoveEdgeEndpoint,
}: EdgeOptions): SchemaFlowEdge[] {
  const tableColMap = new Map(
    tables.map((tbl) => [
      tbl.name,
      new Map((tbl.columns ?? []).map((c, idx) => [c.name, idx])),
    ]),
  );
  const tableHeightMap = new Map(
    tables.map((tbl) => [
      tbl.name,
      estimateDiagramNodeHeight((tbl.columns ?? []).length, Boolean(tbl.description)),
    ]),
  );

  const nodeRects: DiagramNodeRect[] = tables.map((tbl) => {
    const pos = positions[tbl.name] ?? { x: 40, y: 40 };
    return {
      id: tbl.name,
      x: pos.x,
      y: pos.y,
      width: DIAGRAM_NODE_WIDTH,
      height: tableHeightMap.get(tbl.name) ?? 180,
    };
  });
  const rectByTable = new Map(nodeRects.map((r) => [r.id, r]));

  const drafts: EdgeDraft[] = [];
  const portGroups = new Map<string, string[]>();

  const registerPort = (portKey: string, token: string) => {
    const list = portGroups.get(portKey);
    if (list) list.push(token);
    else portGroups.set(portKey, [token]);
  };

  relationships.forEach((rel, idx) => {
    const from = parseRef(rel.from);
    const to = parseRef(rel.to);
    if (!from.table || !to.table) return;

    const edgeId = `rel-${idx}-${rel.from}-${rel.to}`;
    const relKey = makeRelationKey(rel);
    const fromColIdx = tableColMap.get(from.table)?.get(from.column);
    const toColIdx = tableColMap.get(to.table)?.get(to.column);
    const fromHasVisibleCol =
      fromColIdx !== undefined && fromColIdx < DIAGRAM_MAX_COLLAPSED_COLUMNS;
    const toHasVisibleCol =
      toColIdx !== undefined && toColIdx < DIAGRAM_MAX_COLLAPSED_COLUMNS;

    const autoSides = resolveAutoEdgeSides(
      positions[from.table],
      tableHeightMap.get(from.table) ?? 180,
      positions[to.table],
      tableHeightMap.get(to.table) ?? 180,
      from.table === to.table,
    );
    const override = sideOverrides[relKey];
    const sourceSide = override?.sourceSide ?? autoSides.sourceSide;
    const targetSide = override?.targetSide ?? autoSides.targetSide;
    const sourceRatio = override?.sourceRatio ?? null;
    const targetRatio = override?.targetRatio ?? null;

    const sourceAnchor =
      (sourceSide === "left" || sourceSide === "right") && fromHasVisibleCol
        ? from.column
        : "__table__";
    const targetAnchor =
      (targetSide === "left" || targetSide === "right") && toHasVisibleCol
        ? to.column
        : "__table__";

    const sourceHandle = `source:${sourceSide}:${sourceAnchor}`;
    const targetHandle = `target:${targetSide}:${targetAnchor}`;

    const sourcePortKey =
      sourceRatio == null ? `${from.table}:${sourceSide}:${sourceAnchor}` : null;
    const targetPortKey =
      targetRatio == null ? `${to.table}:${targetSide}:${targetAnchor}` : null;

    if (sourcePortKey) registerPort(sourcePortKey, `${edgeId}:src`);
    if (targetPortKey) registerPort(targetPortKey, `${edgeId}:tgt`);

    drafts.push({
      rel,
      idx,
      from,
      to,
      edgeId,
      relKey,
      sourceSide,
      targetSide,
      sourceRatio,
      targetRatio,
      sourceHandle,
      targetHandle,
      sourcePortKey,
      targetPortKey,
    });
  });

  const resolveSlotOffset = (portKey: string | null, token: string, side: EdgeSide): number => {
    if (!portKey) return 0;
    const group = portGroups.get(portKey);
    if (!group || group.length <= 1) return 0;
    const slotIdx = group.indexOf(token);
    if (slotIdx === -1) return 0;
    const isVertical = side === "left" || side === "right";
    const step = isVertical ? (group.length === 2 ? 14 : 10) : 28;
    return Math.round((slotIdx - (group.length - 1) / 2) * step);
  };

  return drafts.map((d) => {
    const isSelected = activeEdgeId === d.edgeId;
    const isRelated =
      isSelected ||
      (activeTable !== null && (d.from.table === activeTable || d.to.table === activeTable));
    const dimmed =
      activeEdgeId !== null
        ? !isSelected
        : activeTable !== null && !isRelated;

    const sourceAccent = tableAccentMap.get(d.from.table) ?? SCHEMA_TABLE_PALETTE[0]!;
    const targetAccent = tableAccentMap.get(d.to.table) ?? SCHEMA_TABLE_PALETTE[1]!;
    const sourceColor = isDark ? sourceAccent.strokeDark : sourceAccent.strokeLight;
    const targetColor = isDark ? targetAccent.strokeDark : targetAccent.strokeLight;
    const relationLabel = `${d.rel.from} → ${d.rel.to}`;

    return {
      id: d.edgeId,
      type: "schemaFlow",
      source: d.from.table,
      target: d.to.table,
      sourceHandle: d.sourceHandle,
      targetHandle: d.targetHandle,
      data: {
        relKey: d.relKey,
        sourceColor,
        targetColor,
        labelText:
          d.from.column && d.to.column
            ? `${d.from.column} → ${d.to.column}`
            : d.rel.type ?? undefined,
        dragHandleLabel: t("chat.diagramEdgeDragHandle", { relation: relationLabel }),
        dragSourceLabel: t("chat.diagramEdgeDragSource", { relation: relationLabel }),
        dragTargetLabel: t("chat.diagramEdgeDragTarget", { relation: relationLabel }),
        sourceSide: d.sourceSide,
        targetSide: d.targetSide,
        sourceRatio: d.sourceRatio,
        targetRatio: d.targetRatio,
        sourceSlotOffset: resolveSlotOffset(d.sourcePortKey, `${d.edgeId}:src`, d.sourceSide),
        targetSlotOffset: resolveSlotOffset(d.targetPortKey, `${d.edgeId}:tgt`, d.targetSide),
        sourceRect: rectByTable.get(d.from.table),
        targetRect: rectByTable.get(d.to.table),
        waypoint: waypoints[d.relKey] ?? null,
        animatedFlow: animate,
        isRelated,
        isSelected,
        dimmed,
        isDark,
        edgeIndex: d.idx,
        nodeRects,
        onSelectEdge,
        onMoveEdge,
        onMoveEdgeEndpoint,
      },
      markerEnd: {
        type: MarkerType.ArrowClosed,
        width: 16,
        height: 16,
        color: targetColor,
      },
    } satisfies SchemaFlowEdge;
  });
}
