import type { SemanticRelationshipSummary } from "@/features/chat/api";
import { makeRelationKey, type EdgeSidePreference } from "@/lib/diagramLayout";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";
import type { EdgeSideChoice, PointMap, SelectedEdge } from "./types";
import { parseRef } from "./tablePositions";

interface SelectedEdgeOptions {
  relationships: SemanticRelationshipSummary[];
  edgeSideOverrides: Record<string, EdgeSidePreference>;
  edgeWaypoints: PointMap;
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  isDark: boolean;
}

/** Datos de la conexión elegida para su barra; `null` si ya no existe. */
export function describeSelectedEdge(
  selectedEdgeId: string,
  { relationships, edgeSideOverrides, edgeWaypoints, tableAccentMap, isDark }: SelectedEdgeOptions,
): SelectedEdge | null {
  const matchedIdx = relationships.findIndex(
    (rel, idx) => `rel-${idx}-${rel.from}-${rel.to}` === selectedEdgeId,
  );
  if (matchedIdx === -1) return null;
  const rel = relationships[matchedIdx]!;
  const from = parseRef(rel.from);
  const to = parseRef(rel.to);
  const relKey = makeRelationKey(rel);
  const pref = edgeSideOverrides[relKey];
  const sourceAccent = tableAccentMap.get(from.table) ?? SCHEMA_TABLE_PALETTE[0]!;
  const targetAccent = tableAccentMap.get(to.table) ?? SCHEMA_TABLE_PALETTE[1]!;
  return {
    edgeId: selectedEdgeId,
    relKey,
    fromText: rel.from,
    toText: rel.to,
    sourceColor: isDark ? sourceAccent.strokeDark : sourceAccent.strokeLight,
    targetColor: isDark ? targetAccent.strokeDark : targetAccent.strokeLight,
    sourceSide: (pref?.sourceSide ?? "auto") as EdgeSideChoice,
    targetSide: (pref?.targetSide ?? "auto") as EdgeSideChoice,
    hasCustomWaypoint: Boolean(
      edgeWaypoints[relKey] || pref?.sourceRatio != null || pref?.targetRatio != null,
    ),
  };
}
