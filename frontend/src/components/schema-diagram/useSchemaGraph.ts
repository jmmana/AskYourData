import { useMemo } from "react";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import type { StoredDiagramLayout } from "@/lib/diagramLayout";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";
import { buildCards, buildNodes } from "./buildCards";
import { buildSchemaEdges } from "./buildEdges";
import { computePositions } from "./tablePositions";

interface SchemaGraphOptions {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  layout: StoredDiagramLayout;
  expanded: ReadonlySet<string>;
  search: string;
  selectedTable: string | null;
  selectedColumn: string | null;
  selectedEdgeId: string | null;
  animate: boolean;
  isDark: boolean;
}

/** Del modelo y lo que la persona tiene elegido, a las tarjetas y líneas que se dibujan. */
export function useSchemaGraph({
  tables,
  relationships,
  tableAccentMap,
  layout,
  expanded,
  search,
  selectedTable,
  selectedColumn,
  selectedEdgeId,
  animate,
  isDark,
}: SchemaGraphOptions) {
  const layoutMode = layout.layoutMode ?? "flow";
  const positions = useMemo(
    () => ({
      ...Object.fromEntries(computePositions(tables, relationships, layoutMode)),
      ...layout.positions,
    }),
    [tables, relationships, layoutMode, layout.positions],
  );
  const cards = useMemo(
    () =>
      buildCards({
        tables,
        relationships,
        tableAccentMap,
        expanded,
        search,
        selectedTable,
        selectedColumn,
        isDark,
      }),
    [tables, relationships, tableAccentMap, expanded, search, selectedTable, selectedColumn, isDark],
  );
  const { edges, labels, ports } = useMemo(
    () =>
      buildSchemaEdges({
        cards,
        relationships,
        selection: { table: selectedTable, edgeId: selectedEdgeId },
        animate,
        layout,
      }),
    [cards, relationships, selectedTable, selectedEdgeId, animate, layout],
  );
  const nodes = useMemo(() => buildNodes(cards, positions, ports), [cards, positions, ports]);

  return { positions, cards, nodes, edges, labels };
}
