import type { DiagramNode, DiagramPoint, DiagramPort } from "@warlockcode/warui-core";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import { CARD_NODE_STYLE } from "@/components/cardNodeStyle";
import { SCHEMA_TABLE_PALETTE, type SchemaTableColorTheme } from "@/lib/schemaColors";
import { CARD_WIDTH, cardHeight, MAX_COLLAPSED_COLUMNS } from "./cardSize";
import { parseRef } from "./tablePositions";
import type { TableCardData } from "./types";

interface CardOptions {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  expanded: ReadonlySet<string>;
  search: string;
  selectedTable: string | null;
  selectedColumn: string | null;
  isDark: boolean;
}

/** Lo que muestra cada tabla: columnas con sus llaves, color y resaltado. */
export function buildCards({
  tables,
  relationships,
  tableAccentMap,
  expanded,
  search,
  selectedTable,
  selectedColumn,
  isDark,
}: CardOptions): Map<string, TableCardData> {
  const foreignKeys = new Set(relationships.map((rel) => rel.from.trim()));
  const linked = new Set(relationships.flatMap((rel) => [rel.from.trim(), rel.to.trim()]));
  const related = new Set([selectedTable]);
  for (const rel of relationships) {
    const from = parseRef(rel.from).table;
    const to = parseRef(rel.to).table;
    if (from === selectedTable) related.add(to);
    if (to === selectedTable) related.add(from);
  }
  const query = search.trim().toLowerCase();
  const matches = (text?: string | null) => (text ?? "").toLowerCase().includes(query);

  return new Map(
    tables.map((table) => {
      const columns = table.columns ?? [];
      const primaryKey = new Set(table.primary_key ?? []);
      const accent = tableAccentMap.get(table.name) ?? SCHEMA_TABLE_PALETTE[0]!;
      const found =
        matches(table.name) || matches(table.description) || columns.some((c) => matches(c.name));
      return [
        table.name,
        {
          name: table.name,
          description: table.description,
          columns: columns.map((column) => ({
            ...column,
            isPk: primaryKey.has(column.name) || (primaryKey.size === 0 && column.name === "id"),
            isFk: foreignKeys.has(`${table.name}.${column.name}`),
            isLinked: linked.has(`${table.name}.${column.name}`),
          })),
          foldable: Math.max(0, columns.length - MAX_COLLAPSED_COLUMNS),
          expanded: expanded.has(table.name),
          accent,
          accentColor: isDark ? accent.strokeDark : accent.strokeLight,
          dimmed: query !== "" ? !found : selectedTable !== null && !related.has(table.name),
          highlighted: (query !== "" && found) || table.name === selectedTable,
          selectedColumn: table.name === selectedTable ? selectedColumn : null,
        },
      ];
    }),
  );
}

export const cardSize = (card: TableCardData) => ({
  width: CARD_WIDTH,
  height: cardHeight(card.columns.length, Boolean(card.description), card.expanded),
});

/** Columnas a la vista de una tarjeta, abierta o recogida. */
export const shownColumns = (card: TableCardData) =>
  card.expanded ? card.columns : card.columns.slice(0, MAX_COLLAPSED_COLUMNS);

/** Los nodos de `war-diagram`: el sitio de cada tarjeta y los puntos de donde salen sus líneas. */
export function buildNodes(
  cards: Map<string, TableCardData>,
  positions: Record<string, DiagramPoint>,
  ports: Map<string, DiagramPort[]>,
): DiagramNode[] {
  return [...cards.values()].map((card) => ({
    id: card.name,
    type: "table",
    ...(positions[card.name] ?? { x: 40, y: 40 }),
    ...cardSize(card),
    ports: ports.get(card.name),
    style: CARD_NODE_STYLE,
    data: { label: card.name },
  }));
}
