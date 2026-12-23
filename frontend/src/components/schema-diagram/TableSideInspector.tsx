import { Check, Database, MessageSquare, MessageSquareText, X } from "lucide-react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import { useI18n } from "@/lib/i18n";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";
import { TableColorPicker } from "./TableColorPicker";
import { InspectorColumnList } from "./InspectorColumnList";

interface TableSideInspectorProps {
  table: SemanticTableSummary;
  accent: SchemaTableColorTheme;
  isDark: boolean;
  locale: string;
  hasColorConflict: boolean;
  activeColumn: string | null;
  relations: Array<{ rel: SemanticRelationshipSummary; edgeId: string }>;
  onClose: () => void;
  onSelectColumn: (colName: string) => void;
  onPickColor: (colorId: string | null) => void;
  onSelectRelation: (edgeId: string) => void;
  onSaveAnnotations: (payload: {
    description: string | null;
    columnComments: Record<string, string | null>;
  }) => Promise<boolean>;
  onAskTable?: (tableName: string) => void;
}

export function TableSideInspector({
  table,
  accent,
  isDark,
  locale,
  hasColorConflict,
  activeColumn,
  relations,
  onClose,
  onSelectColumn,
  onPickColor,
  onSelectRelation,
  onSaveAnnotations,
  onAskTable,
}: TableSideInspectorProps) {
  const { t } = useI18n();
  const [tableComment, setTableComment] = useState(() => table.description ?? "");
  const [columnDrafts, setColumnDrafts] = useState<Record<string, string>>(() =>
    Object.fromEntries((table.columns ?? []).map((c) => [c.name, c.description ?? ""])),
  );
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");

  const columns = table.columns ?? [];
  const selectedColumnMeta =
    activeColumn && columns.some((c) => c.name === activeColumn) ? activeColumn : null;
  const accentHex = isDark ? accent.strokeDark : accent.strokeLight;

  const handleSave = async () => {
    setSaveState("saving");
    const cleanTableComment = tableComment.trim() === "" ? null : tableComment.trim();
    const columnComments: Record<string, string | null> = {};
    for (const col of columns) {
      const val = (columnDrafts[col.name] ?? "").trim();
      columnComments[col.name] = val === "" ? null : val;
    }
    const ok = await onSaveAnnotations({
      description: cleanTableComment,
      columnComments,
    });
    setSaveState(ok ? "saved" : "error");
  };

  return (
    <aside
      aria-label={table.name}
      className="flex h-full w-80 shrink-0 flex-col border-l border-border bg-card text-card-foreground shadow-lg sm:w-96"
    >
      {/* Cabecera de la tabla seleccionada */}
      <div className={`flex items-start justify-between gap-2 border-b border-border px-4 py-3 ${accent.headerBg}`}>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span
              className="inline-block size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: accentHex }}
              aria-hidden
            />
            <Database className={`size-4 shrink-0 ${accent.iconText}`} aria-hidden />
            <h3 className="truncate font-mono text-sm font-semibold text-foreground">
              {table.name}
            </h3>
            <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
              {columns.length} col
            </span>
          </div>
          {onAskTable && (
            <Button
              type="button"
              size="sm"
              onClick={() => onAskTable(table.name)}
              className="mt-2 h-7 gap-1.5 bg-[#4F46E5] px-2.5 text-xs text-white hover:bg-[#4338CA] whitespace-nowrap shrink-0"
            >
              <MessageSquare className="size-3.5" aria-hidden />
              <span>{t("chat.diagramAskTable", { table: table.name })}</span>
            </Button>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label={t("chat.diagramPanelClose")}
          className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
        <TableColorPicker
          accent={accent}
          isDark={isDark}
          locale={locale}
          hasColorConflict={hasColorConflict}
          onPickColor={onPickColor}
        />

        {/* Comentario de tabla enviado a la IA */}
        <div>
          <label
            htmlFor="diagram-table-comment"
            className="mb-1.5 block text-xs font-semibold text-foreground"
          >
            {t("chat.diagramTableComment")}
          </label>
          <textarea
            id="diagram-table-comment"
            rows={3}
            value={tableComment}
            onChange={(event) => {
              setTableComment(event.target.value);
              if (saveState === "saved" || saveState === "error") setSaveState("idle");
            }}
            placeholder={t("chat.diagramTableCommentPlaceholder")}
            className="w-full resize-y rounded-lg border border-input bg-background px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
          />
        </div>

        {/* Comentario de columna seleccionada */}
        <div className="rounded-lg border border-border bg-muted/25 p-3">
          {selectedColumnMeta ? (
            <>
              <label
                htmlFor="diagram-column-comment"
                className="mb-1.5 flex items-center gap-1.5 font-mono text-xs font-semibold text-foreground"
              >
                <MessageSquareText className="size-3.5 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
                <span>{t("chat.diagramColumnComment", { column: selectedColumnMeta })}</span>
              </label>
              <textarea
                id="diagram-column-comment"
                rows={3}
                value={columnDrafts[selectedColumnMeta] ?? ""}
                onChange={(event) => {
                  const val = event.target.value;
                  setColumnDrafts((prev) => ({ ...prev, [selectedColumnMeta]: val }));
                  if (saveState === "saved" || saveState === "error") setSaveState("idle");
                }}
                placeholder={t("chat.diagramColumnCommentPlaceholder")}
                className="w-full resize-y rounded-lg border border-input bg-background px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
              />
            </>
          ) : (
            <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <MessageSquareText className="size-3.5 shrink-0" aria-hidden />
              <span>{t("chat.diagramSelectColumnHint")}</span>
            </p>
          )}
        </div>

        {/* Guardar comentarios */}
        <div className="flex items-center justify-between gap-2">
          <Button
            type="button"
            size="sm"
            disabled={saveState === "saving"}
            onClick={() => void handleSave()}
            className="h-8 gap-1.5 bg-[#4F46E5] px-3 text-xs text-white hover:bg-[#4338CA] whitespace-nowrap shrink-0"
          >
            <Check className="size-3.5" aria-hidden />
            <span>
              {saveState === "saving"
                ? t("chat.diagramSavingAnnotations")
                : t("chat.diagramSaveAnnotations")}
            </span>
          </Button>
          {saveState === "saved" && (
            <span className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
              {t("chat.diagramSavedAnnotations")}
            </span>
          )}
          {saveState === "error" && (
            <span className="text-xs font-medium text-destructive">
              Error al guardar
            </span>
          )}
        </div>

        <InspectorColumnList
          columns={columns}
          columnDrafts={columnDrafts}
          selectedColumnMeta={selectedColumnMeta}
          onSelectColumn={onSelectColumn}
        />

        {/* Relaciones de esta tabla */}
        {relations.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-semibold text-foreground">
              {t("chat.diagramFlowLegend")}
            </p>
            <div className="flex flex-col gap-1.5">
              {relations.map(({ rel, edgeId }) => (
                <button
                  key={edgeId}
                  type="button"
                  onClick={() => onSelectRelation(edgeId)}
                  className="rounded-md border border-border bg-background px-2.5 py-1.5 text-left font-mono text-[11px] text-muted-foreground transition-colors hover:border-[#4F46E5]/50 hover:text-foreground"
                >
                  {rel.from} → {rel.to}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}
