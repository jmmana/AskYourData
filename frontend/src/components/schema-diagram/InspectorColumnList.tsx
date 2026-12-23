import { MessageSquareText } from "lucide-react";
import type { SemanticTableSummary } from "@/features/chat/api";
import { useI18n } from "@/lib/i18n";

interface InspectorColumnListProps {
  columns: NonNullable<SemanticTableSummary["columns"]>;
  columnDrafts: Record<string, string>;
  selectedColumnMeta: string | null;
  onSelectColumn: (colName: string) => void;
}

/** Columnas de la tabla, con marca en las que tienen comentario. */
export function InspectorColumnList({
  columns,
  columnDrafts,
  selectedColumnMeta,
  onSelectColumn,
}: InspectorColumnListProps) {
  const { t } = useI18n();
  return (
    <div>
      <p className="mb-2 text-xs font-semibold text-foreground">
        {t("chat.diagramColumnsList", { count: columns.length })}
      </p>
      <div className="max-h-56 divide-y divide-border/60 overflow-y-auto rounded-lg border border-border bg-background">
        {columns.map((col) => {
          const hasComment = Boolean((columnDrafts[col.name] ?? "").trim());
          const isSelectedCol = selectedColumnMeta === col.name;
          return (
            <button
              key={col.name}
              type="button"
              onClick={() => onSelectColumn(col.name)}
              className={`flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left transition-colors ${
                isSelectedCol
                  ? "bg-indigo-50 text-foreground dark:bg-indigo-950/50"
                  : "hover:bg-muted/50"
              }`}
            >
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="truncate font-mono text-xs font-medium text-foreground">
                    {col.name}
                  </span>
                  <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                    {col.type ?? col.role ?? ""}
                  </span>
                </div>
                {hasComment && (
                  <p className="truncate text-[11px] text-muted-foreground">
                    {columnDrafts[col.name]}
                  </p>
                )}
              </div>
              <MessageSquareText
                className={`size-3.5 shrink-0 ${
                  hasComment
                    ? "text-[#4F46E5] dark:text-cyan-400"
                    : "text-muted-foreground/40"
                }`}
                aria-hidden
              />
            </button>
          );
        })}
      </div>
    </div>
  );
}
