import {
  applyEdgeEndpointSlotOffset,
  DIAGRAM_NODE_WIDTH,
  estimateDiagramNodeHeight,
  resolveHandleAnchorPoint,
  resolvePerimeterAnchorPoint,
  type ExportableEdge,
  type ExportableNode,
} from "@/lib/diagramExport";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";
import type { SchemaFlowEdge, SchemaFlowNode } from "./types";

/** Lo que se ve en pantalla, con la forma que necesita el exportador de PNG. */
export function toExportItems(
  currentNodes: SchemaFlowNode[],
  currentEdges: SchemaFlowEdge[],
  tableAccentMap: Map<string, SchemaTableColorTheme>,
  isDark: boolean,
): { nodes: ExportableNode[]; edges: ExportableEdge[] } {
  const exportNodes: ExportableNode[] = currentNodes.map((n) => {
    const cols = n.data.columns ?? [];
    const h = estimateDiagramNodeHeight(cols.length, Boolean(n.data.description));
    const accent = tableAccentMap.get(n.id) ?? n.data.accent;
    return {
      id: n.id,
      x: n.position.x,
      y: n.position.y,
      width: DIAGRAM_NODE_WIDTH,
      height: h,
      tableName: n.data.tableName,
      description: n.data.description,
      columns: cols,
      accent,
      accentColor: isDark ? accent.strokeDark : accent.strokeLight,
    };
  });
  const nodeById = new Map(exportNodes.map((n) => [n.id, n]));
  const exportEdges: ExportableEdge[] = currentEdges
    .map((edge, idx) => {
      const src = nodeById.get(edge.source);
      const tgt = nodeById.get(edge.target);
      if (!src || !tgt) return null;
      const baseSource =
        edge.data?.sourceRatio != null && edge.data?.sourceSide
          ? resolvePerimeterAnchorPoint(src, edge.data.sourceSide, edge.data.sourceRatio)
          : resolveHandleAnchorPoint(src, edge.sourceHandle, "source");
      const baseTarget =
        edge.data?.targetRatio != null && edge.data?.targetSide
          ? resolvePerimeterAnchorPoint(tgt, edge.data.targetSide, edge.data.targetRatio)
          : resolveHandleAnchorPoint(tgt, edge.targetHandle, "target");
      const sPt =
        edge.data?.sourceRatio == null
          ? applyEdgeEndpointSlotOffset(
              baseSource,
              baseSource.position,
              src,
              edge.data?.sourceSlotOffset ?? 0,
            )
          : baseSource;
      const tPt =
        edge.data?.targetRatio == null
          ? applyEdgeEndpointSlotOffset(
              baseTarget,
              baseTarget.position,
              tgt,
              edge.data?.targetSlotOffset ?? 0,
            )
          : baseTarget;
      return {
        sourceX: sPt.x,
        sourceY: sPt.y,
        targetX: tPt.x,
        targetY: tPt.y,
        sourcePosition: baseSource.position,
        targetPosition: baseTarget.position,
        sourceColor: edge.data?.sourceColor ?? src.accentColor,
        targetColor: edge.data?.targetColor ?? tgt.accentColor,
        labelText: edge.data?.labelText,
        edgeIndex: edge.data?.edgeIndex ?? idx,
        waypoint: edge.data?.waypoint ?? null,
      };
    })
    .filter((e): e is NonNullable<typeof e> => e !== null);
  return { nodes: exportNodes, edges: exportEdges };
}
