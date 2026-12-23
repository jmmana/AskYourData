import { useCallback } from "react";
import type { EdgeSidePreference, LayoutMode } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";
import { buildSchemaEdges } from "./buildEdges";
import { buildSchemaNodes } from "./buildNodes";
import type { PointMap, SchemaFlowProps } from "./types";
import type { EdgeRouting } from "./useEdgeRouting";

interface GraphBuilderOptions extends Pick<SchemaFlowProps, "relationships"> {
  effectiveTables: SchemaFlowProps["tables"];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  routing: Pick<EdgeRouting, "handleMoveEdge" | "handleMoveEdgeEndpoint">;
  onSelectEdge: (edgeId: string) => void;
  onSelectColumn: (tableName: string, columnName: string) => void;
}

/** Arma nodos y conexiones con las tablas, los colores y los textos vigentes. */
export function useGraphBuilders({
  effectiveTables,
  relationships,
  tableAccentMap,
  routing: { handleMoveEdge, handleMoveEdgeEndpoint },
  onSelectEdge,
  onSelectColumn,
}: GraphBuilderOptions) {
  const { t } = useI18n();

  const buildNodes = (
    mode: LayoutMode,
    query: string,
    activeTable: string | null,
    activeColumn: string | null,
    darkMode: boolean,
    savedPositions?: PointMap,
  ) =>
    buildSchemaNodes({
      tables: effectiveTables,
      relationships,
      tableAccentMap,
      search: query,
      selectedTable: activeTable,
      selectedColumn: activeColumn,
      isDark: darkMode,
      mode,
      savedPositions,
      onSelectColumn,
      t,
    });

  const buildEdges = useCallback(
    (
      activeTable: string | null,
      activeEdgeId: string | null,
      animate: boolean,
      darkMode: boolean,
      positions: PointMap,
      sideOverrides: Record<string, EdgeSidePreference>,
      waypoints: PointMap,
    ) =>
      buildSchemaEdges({
        tables: effectiveTables,
        relationships,
        tableAccentMap,
        selection: { table: activeTable, edgeId: activeEdgeId },
        animate,
        isDark: darkMode,
        positions,
        sideOverrides,
        waypoints,
        t,
        onSelectEdge,
        onMoveEdge: handleMoveEdge,
        onMoveEdgeEndpoint: handleMoveEdgeEndpoint,
      }),
    [
      effectiveTables,
      relationships,
      tableAccentMap,
      onSelectEdge,
      handleMoveEdge,
      handleMoveEdgeEndpoint,
      t,
    ],
  );

  return { buildNodes, buildEdges };
}
