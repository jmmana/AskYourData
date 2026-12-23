import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import type { LayoutMode } from "@/lib/diagramLayout";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";
import type { PointMap, SchemaFlowNode, TableColumnItem, Translate } from "./types";
import { computePositions, parseRef } from "./tablePositions";

interface NodeLook {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  search: string;
  selectedTable: string | null;
  selectedColumn: string | null;
  isDark: boolean;
}

interface NodeOptions extends NodeLook {
  mode: LayoutMode;
  savedPositions?: PointMap;
  onSelectColumn: (tableName: string, columnName: string) => void;
  t: Translate;
}

/** Nodos del diagrama desde cero: posición guardada o calculada, columnas y resaltado. */
export function buildSchemaNodes({
  tables,
  relationships,
  tableAccentMap,
  search,
  selectedTable,
  selectedColumn,
  isDark,
  mode,
  savedPositions,
  onSelectColumn,
  t,
}: NodeOptions): SchemaFlowNode[] {
  const fkSet = new Set(relationships.map((rel) => rel.from.trim()));
  const linkedColumnSet = new Set(
    relationships.flatMap((rel) => [rel.from.trim(), rel.to.trim()]),
  );
  const positions = computePositions(tables, relationships, mode);
  const q = search.trim().toLowerCase();

  return tables.map((tbl) => {
    const accent = tableAccentMap.get(tbl.name) ?? SCHEMA_TABLE_PALETTE[0]!;
    const accentColor = isDark ? accent.strokeDark : accent.strokeLight;
    const pkSet = new Set(tbl.primary_key ?? []);
    const cols: TableColumnItem[] = (tbl.columns ?? []).map((c) => {
      const full = `${tbl.name}.${c.name}`;
      const isPk = pkSet.has(c.name) || (pkSet.size === 0 && c.name === "id");
      const isFk = fkSet.has(full);
      const isLinked = linkedColumnSet.has(full);
      return {
        name: c.name,
        type: c.type,
        role: c.role,
        description: c.description,
        hidden: c.hidden,
        isPk,
        isFk,
        isLinked,
      };
    });

    const matchesSearch =
      q === "" ||
      tbl.name.toLowerCase().includes(q) ||
      (tbl.description ?? "").toLowerCase().includes(q) ||
      cols.some((c) => c.name.toLowerCase().includes(q));

    const relatedToSelected =
      selectedTable !== null &&
      (tbl.name === selectedTable ||
        relationships.some((rel) => {
          const fromTbl = parseRef(rel.from).table;
          const toTbl = parseRef(rel.to).table;
          return (
            (fromTbl === selectedTable && toTbl === tbl.name) ||
            (toTbl === selectedTable && fromTbl === tbl.name)
          );
        }));

    const saved = savedPositions?.[tbl.name];
    const position = saved ?? positions.get(tbl.name) ?? { x: 40, y: 40 };

    return {
      id: tbl.name,
      type: "schemaTable",
      position,
      data: {
        tableName: tbl.name,
        description: tbl.description,
        columns: cols,
        totalColumns: cols.length,
        accent,
        accentColor,
        dimmed: q !== "" ? !matchesSearch : selectedTable !== null && !relatedToSelected,
        highlighted: (q !== "" && matchesSearch) || tbl.name === selectedTable,
        selectedColumn: tbl.name === selectedTable ? selectedColumn : null,
        onSelectColumn,
        hasCommentLabel: (column: string) => t("chat.diagramColumnHasComment", { column }),
        noCommentLabel: (column: string) => t("chat.diagramColumnNoCommentAria", { column }),
        noCommentTitle: t("chat.diagramColumnNoComment"),
        showMoreLabel: (count: number) => t("chat.diagramShowMore", { count }),
        showLessLabel: t("chat.diagramShowLess"),
      },
    };
  });
}

/** Los mismos nodos con el resaltado, el tema, los colores y los comentarios al día. */
export function refreshSchemaNodes(
  prev: SchemaFlowNode[],
  {
    tables,
    relationships,
    tableAccentMap,
    search,
    selectedTable,
    selectedColumn,
    isDark,
  }: NodeLook,
): SchemaFlowNode[] {
  const q = search.trim().toLowerCase();
  const effectiveMap = new Map(tables.map((tbl) => [tbl.name, tbl]));
  return prev.map((node) => {
    const latestTable = effectiveMap.get(node.data.tableName);
    const accent = tableAccentMap.get(node.data.tableName) ?? node.data.accent;
    const accentColor = isDark ? accent.strokeDark : accent.strokeLight;
    const latestDesc = latestTable ? latestTable.description : node.data.description;
    const latestCols = latestTable
      ? node.data.columns.map((col) => {
          const matched = (latestTable.columns ?? []).find((c) => c.name === col.name);
          return matched ? { ...col, description: matched.description } : col;
        })
      : node.data.columns;

    const matchesSearch =
      q === "" ||
      node.data.tableName.toLowerCase().includes(q) ||
      (latestDesc ?? "").toLowerCase().includes(q) ||
      latestCols.some((c) => c.name.toLowerCase().includes(q));

    const relatedToSelected =
      selectedTable !== null &&
      (node.data.tableName === selectedTable ||
        relationships.some((rel) => {
          const fromTbl = parseRef(rel.from).table;
          const toTbl = parseRef(rel.to).table;
          return (
            (fromTbl === selectedTable && toTbl === node.data.tableName) ||
            (toTbl === selectedTable && fromTbl === node.data.tableName)
          );
        }));

    return {
      ...node,
      data: {
        ...node.data,
        description: latestDesc,
        columns: latestCols,
        accent,
        accentColor,
        selectedColumn: node.data.tableName === selectedTable ? selectedColumn : null,
        dimmed: q !== "" ? !matchesSearch : selectedTable !== null && !relatedToSelected,
        highlighted: (q !== "" && matchesSearch) || node.data.tableName === selectedTable,
      },
    };
  });
}
