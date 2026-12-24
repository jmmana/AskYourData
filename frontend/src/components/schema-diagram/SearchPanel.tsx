import { AlertTriangle, Search, X } from "lucide-react";
import type { SemanticTableSummary } from "@/features/chat/api";
import { useI18n } from "@/lib/i18n";
import {
  findTableColorConflicts,
  SCHEMA_TABLE_PALETTE,
  type SchemaTableColorTheme,
} from "@/lib/schemaColors";

interface SearchPanelProps {
  tables: SemanticTableSummary[];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  colorConflicts: ReturnType<typeof findTableColorConflicts>;
  isDark: boolean;
  search: string;
  selectedTable: string | null;
  onSearch: (value: string) => void;
  onToggleTable: (tableName: string) => void;
  onFixColors: () => void;
}

/** Buscador, selector rápido de tablas y aviso de colores que se confunden. */
export function SearchPanel({
  tables,
  tableAccentMap,
  colorConflicts,
  isDark,
  search,
  selectedTable,
  onSearch,
  onToggleTable,
  onFixColors,
}: SearchPanelProps) {
  const { t } = useI18n();
  return (
    // Deja libre la esquina del botón de opciones, por muchas tablas que haya.
    <div className="flex max-w-[calc(100cqw-6rem)] flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2 rounded-lg border border-border bg-card/95 px-2.5 py-1.5 shadow-sm backdrop-blur-sm">
            <Search className="size-3.5 text-muted-foreground" aria-hidden />
            <input
              type="text"
              value={search}
              onChange={(event) => onSearch(event.target.value)}
              placeholder={t("chat.diagramSearch")}
              aria-label={t("chat.diagramSearch")}
              className="w-44 bg-transparent text-xs text-foreground placeholder:text-muted-foreground focus:outline-none sm:w-52"
            />
            {search && (
              <button
                type="button"
                onClick={() => onSearch("")}
                aria-label="Limpiar búsqueda"
                className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
              >
                <X className="size-3" aria-hidden />
              </button>
            )}
          </div>

          <div className="hidden min-w-0 items-center gap-1 overflow-x-auto rounded-lg border border-border bg-card/95 p-1 shadow-sm backdrop-blur-sm xl:flex">
            {tables.map((tbl) => {
              const accent = tableAccentMap.get(tbl.name) ?? SCHEMA_TABLE_PALETTE[0]!;
              const dotColor = isDark ? accent.strokeDark : accent.strokeLight;
              const active = selectedTable === tbl.name;
              return (
                <button
                  key={tbl.name}
                  type="button"
                  onClick={() => onToggleTable(tbl.name)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-mono text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? "bg-muted text-foreground ring-1 ring-border"
                      : "text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                  }`}
                >
                  <span
                    className="inline-block size-2 rounded-full"
                    style={{ backgroundColor: dotColor }}
                    aria-hidden
                  />
                  <span>{tbl.name}</span>
                </button>
              );
            })}
          </div>
        </div>

        {colorConflicts.length > 0 && (
          <div
            role="status"
            className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-300 bg-amber-50/95 px-3 py-1.5 text-xs text-amber-900 shadow-sm dark:border-amber-700/80 dark:bg-amber-950/90 dark:text-amber-100"
          >
            <AlertTriangle className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
            <span>
              {t("chat.diagramColorConflict", {
                count: colorConflicts.length,
                pairs: colorConflicts
                  .slice(0, 2)
                  .map((c) => `${c.tableA} ↔ ${c.tableB}`)
                  .join(", "),
              })}
            </span>
            <button
              type="button"
              onClick={onFixColors}
              className="rounded-md bg-amber-600 px-2 py-0.5 text-[11px] font-semibold text-white transition-colors hover:bg-amber-700 whitespace-nowrap shrink-0"
            >
              {t("chat.diagramColorFix")}
            </button>
          </div>
        )}
    </div>
  );
}
