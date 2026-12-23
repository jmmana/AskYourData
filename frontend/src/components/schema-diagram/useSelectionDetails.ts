import { useMemo } from "react";
import {
  SCHEMA_TABLE_PALETTE,
  type findTableColorConflicts,
  type SchemaTableColorTheme,
} from "@/lib/schemaColors";
import { describeSelectedEdge } from "./selectedEdge";
import { parseRef } from "./tablePositions";
import type { SchemaFlowProps } from "./types";
import type { EdgeRouting } from "./useEdgeRouting";

interface SelectionDetailsOptions extends Pick<SchemaFlowProps, "relationships"> {
  selectedTable: string | null;
  selectedEdgeId: string | null;
  effectiveTables: SchemaFlowProps["tables"];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  colorConflicts: ReturnType<typeof findTableColorConflicts>;
  routing: Pick<EdgeRouting, "edgeSideOverrides" | "edgeWaypoints">;
  isDark: boolean;
}

/** Lo que muestran el panel lateral y la barra inferior sobre la tabla o la conexión elegida. */
export function useSelectionDetails({
  selectedTable,
  selectedEdgeId,
  effectiveTables,
  relationships,
  tableAccentMap,
  colorConflicts,
  routing: { edgeSideOverrides, edgeWaypoints },
  isDark,
}: SelectionDetailsOptions) {
  const selectedTableMeta = useMemo(
    () =>
      selectedTable ? effectiveTables.find((tbl) => tbl.name === selectedTable) ?? null : null,
    [selectedTable, effectiveTables],
  );

  const selectedAccent = selectedTable
    ? tableAccentMap.get(selectedTable) ?? SCHEMA_TABLE_PALETTE[0]!
    : null;

  const selectedRelations = useMemo(() => {
    if (!selectedTable) return [];
    return relationships
      .map((rel, idx) => ({ rel, edgeId: `rel-${idx}-${rel.from}-${rel.to}` }))
      .filter(({ rel }) => {
        const fromTbl = parseRef(rel.from).table;
        const toTbl = parseRef(rel.to).table;
        return fromTbl === selectedTable || toTbl === selectedTable;
      });
  }, [selectedTable, relationships]);

  const selectedEdgeMeta = useMemo(
    () =>
      selectedEdgeId
        ? describeSelectedEdge(selectedEdgeId, {
            relationships,
            edgeSideOverrides,
            edgeWaypoints,
            tableAccentMap,
            isDark,
          })
        : null,
    [selectedEdgeId, relationships, edgeSideOverrides, edgeWaypoints, tableAccentMap, isDark],
  );

  const selectedTableHasConflict =
    selectedTable !== null &&
    colorConflicts.some((c) => c.tableA === selectedTable || c.tableB === selectedTable);

  return {
    selectedTableMeta,
    selectedAccent,
    selectedRelations,
    selectedEdgeMeta,
    selectedTableHasConflict,
  };
}
