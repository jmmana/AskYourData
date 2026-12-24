import { EyeOff, KeyRound, Link2, MessageSquareText, Table2 } from "lucide-react";
import type { ReactNode } from "react";
import { useI18n } from "@/lib/i18n";
import { shownColumns } from "./buildCards";
import { FOOTER_HEIGHT, headerHeight, ROW_HEIGHT } from "./cardSize";
import type { TableCardData, TableColumnItem } from "./types";

interface TableCardProps {
  card: TableCardData;
  onSelectColumn: (tableName: string, columnName: string) => void;
  onToggle: (tableName: string) => void;
  /** Extremos de la línea elegida que salen de esta tabla. */
  children?: ReactNode;
}

function KeyIcon({ column, accentText }: { column: TableColumnItem; accentText: string }) {
  if (column.isPk) return <KeyRound className="size-3 shrink-0 text-amber-500" aria-label="PK" />;
  if (column.isFk) return <Link2 className={`size-3 shrink-0 ${accentText}`} aria-label="FK" />;
  return <span className="inline-block size-3 shrink-0" aria-hidden />;
}

/**
 * Tarjeta de una tabla sobre su nodo. Solo los botones reciben el ratón: lo demás lo atraviesa,
 * y así `war-diagram` arrastra la tabla desde cualquier parte.
 */
export function TableCard({ card, onSelectColumn, onToggle, children }: TableCardProps) {
  const { t } = useI18n();
  const { accent, accentColor } = card;
  const button = "pointer-events-auto cursor-pointer";

  return (
    <div
      data-table={card.name}
      className={`relative h-full transition-opacity ${card.dimmed ? "opacity-35" : ""}`}
    >
      <div
        className={`h-full overflow-hidden rounded-xl border bg-card text-card-foreground shadow-sm ${
          card.highlighted ? `ring-2 ${accent.ring}` : accent.border
        }`}
      >
        {/* Cabecera con color único y de alto contraste por tabla */}
        <div
          className={`flex flex-col justify-center border-b border-border/70 px-3 ${accent.headerBg}`}
          style={{ height: headerHeight(Boolean(card.description)) }}
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex min-w-0 items-center gap-1.5">
              <span
                className="inline-block size-2.5 shrink-0 rounded-full"
                style={{ backgroundColor: accentColor }}
                aria-hidden
              />
              <Table2 className={`size-3.5 shrink-0 ${accent.iconText}`} aria-hidden />
              <span className="truncate font-mono text-xs font-semibold text-foreground">
                {card.name}
              </span>
            </div>
            <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
              {card.columns.length} col
            </span>
          </div>
          {card.description && (
            <p className="mt-1 line-clamp-1 text-[11px] text-muted-foreground">
              {card.description}
            </p>
          )}
        </div>

        <div className="divide-y divide-border/50 bg-card">
          {shownColumns(card).map((column) => {
            const comment = column.description?.trim();
            const select = () => onSelectColumn(card.name, column.name);
            return (
              <div
                key={column.name}
                style={{ height: ROW_HEIGHT }}
                className={`flex items-center justify-between gap-2 px-3 font-mono text-[11px] ${
                  card.selectedColumn === column.name
                    ? "bg-indigo-50/90 dark:bg-indigo-950/50"
                    : column.isLinked
                      ? accent.rowTint
                      : ""
                }`}
              >
                <div className="flex min-w-0 flex-1 items-center gap-1.5">
                  <KeyIcon column={column} accentText={accent.iconText} />
                  <button
                    type="button"
                    title={column.description ?? undefined}
                    onClick={select}
                    className={`${button} truncate text-left hover:underline ${
                      column.isPk || column.isFk
                        ? "font-semibold text-foreground"
                        : "text-foreground/90"
                    }`}
                  >
                    {column.name}
                  </button>
                  {column.hidden && (
                    <EyeOff
                      className="size-3 shrink-0 text-muted-foreground/80"
                      aria-label="Oculta"
                    />
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  <span className="text-[10px] tabular-nums text-muted-foreground">
                    {column.type ?? column.role ?? ""}
                  </span>
                  <button
                    type="button"
                    onClick={select}
                    aria-label={t(
                      comment ? "chat.diagramColumnHasComment" : "chat.diagramColumnNoCommentAria",
                      { column: column.name },
                    )}
                    title={comment || t("chat.diagramColumnNoComment")}
                    className={`${button} inline-flex size-5 items-center justify-center rounded transition-colors ${
                      comment
                        ? "bg-indigo-50 text-[#4F46E5] hover:bg-indigo-100 dark:bg-indigo-950/60 dark:text-cyan-400 dark:hover:bg-indigo-900/70"
                        : "text-muted-foreground/35 hover:bg-muted hover:text-muted-foreground"
                    }`}
                  >
                    <MessageSquareText className="size-3" aria-hidden />
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {card.foldable > 0 && (
          <button
            type="button"
            onClick={() => onToggle(card.name)}
            style={{ height: FOOTER_HEIGHT }}
            className={`${button} w-full border-t border-border/60 bg-muted/30 px-3 text-center text-[11px] font-medium transition-colors hover:bg-muted ${accent.iconText}`}
          >
            {card.expanded
              ? t("chat.diagramShowLess")
              : t("chat.diagramShowMore", { count: card.foldable })}
          </button>
        )}
      </div>
      {children}
    </div>
  );
}
