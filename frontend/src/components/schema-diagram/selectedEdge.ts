import type { SemanticRelationshipSummary } from "@/features/chat/api";
import { makeRelationKey, type StoredDiagramLayout } from "@/lib/diagramLayout";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";
import type { SelectedEdge } from "./types";
import { edgeIdOf } from "./buildEdges";
import { parseRef } from "./tablePositions";

interface SelectedEdgeOptions {
  relationships: SemanticRelationshipSummary[];
  layout: StoredDiagramLayout;
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  isDark: boolean;
}

/** Datos de la conexión elegida para su barra; `null` si ya no existe. */
export function describeSelectedEdge(
  selectedEdgeId: string,
  { relationships, layout, tableAccentMap, isDark }: SelectedEdgeOptions,
): SelectedEdge | null {
  const rel = relationships.find((item, index) => edgeIdOf(item, index) === selectedEdgeId);
  if (!rel) return null;
  const from = parseRef(rel.from);
  const to = parseRef(rel.to);
  const relKey = makeRelationKey(rel);
  const pref = layout.edgeSides?.[relKey];
  const sourceAccent = tableAccentMap.get(from.table) ?? SCHEMA_TABLE_PALETTE[0]!;
  const targetAccent = tableAccentMap.get(to.table) ?? SCHEMA_TABLE_PALETTE[1]!;
  return {
    edgeId: selectedEdgeId,
    relKey,
    fromText: rel.from,
    toText: rel.to,
    sourceColor: isDark ? sourceAccent.strokeDark : sourceAccent.strokeLight,
    targetColor: isDark ? targetAccent.strokeDark : targetAccent.strokeLight,
    sourceSide: pref?.sourceSide ?? "auto",
    targetSide: pref?.targetSide ?? "auto",
    hasCustomWaypoint: Boolean(
      layout.edgeWaypoints?.[relKey] || pref?.sourceRatio != null || pref?.targetRatio != null,
    ),
  };
}
