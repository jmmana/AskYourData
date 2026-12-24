import { Handle, Position, type NodeProps } from "@xyflow/react";
import { EyeOff, KeyRound, Link2, MessageSquareText, Table2 } from "lucide-react";
import { useState } from "react";
import { DIAGRAM_MAX_COLLAPSED_COLUMNS, DIAGRAM_NODE_WIDTH } from "@/lib/diagramExport";
import type { SchemaFlowNode } from "./types";

export function SchemaTableNode({ data, selected }: NodeProps<SchemaFlowNode>) {
  const [expanded, setExpanded] = useState(false);
  const visibleColumns = expanded
    ? data.columns
    : data.columns.slice(0, DIAGRAM_MAX_COLLAPSED_COLUMNS);
  const hiddenCount = Math.max(0, data.columns.length - DIAGRAM_MAX_COLLAPSED_COLUMNS);
  const { accent, accentColor } = data;

  return (
    <div
      style={{ width: DIAGRAM_NODE_WIDTH }}
      className={`overflow-hidden rounded-xl border bg-card text-card-foreground shadow-sm transition-all ${
        selected || data.highlighted ? `ring-2 ${accent.ring}` : accent.border
      } ${data.dimmed ? "opacity-35" : "opacity-100"}`}
    >
      {/* Puertos en los 4 lados de la tabla (arriba, abajo, izquierda y derecha) */}
      <Handle
        type="target"
        position={Position.Top}
        id="target:top:__table__"
        style={{ left: "44%" }}
        className="!-top-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="source"
        position={Position.Top}
        id="source:top:__table__"
        style={{ left: "56%" }}
        className="!-top-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="target"
        position={Position.Bottom}
        id="target:bottom:__table__"
        style={{ left: "44%" }}
        className="!-bottom-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="source"
        position={Position.Bottom}
        id="source:bottom:__table__"
        style={{ left: "56%" }}
        className="!-bottom-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="target"
        position={Position.Left}
        id="target:left:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="source"
        position={Position.Left}
        id="source:left:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="target"
        position={Position.Right}
        id="target:right:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="source"
        position={Position.Right}
        id="source:right:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />

      {/* Cabecera con color único y de alto contraste por tabla */}
      <div className={`border-b border-border/70 px-3 py-2 ${accent.headerBg}`}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className="inline-block size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: accentColor }}
              aria-hidden
            />
            <Table2 className={`size-3.5 shrink-0 ${accent.iconText}`} aria-hidden />
            <span className="truncate font-mono text-xs font-semibold text-foreground">
              {data.tableName}
            </span>
          </div>
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
            {data.totalColumns} col
          </span>
        </div>
        {data.description && (
          <p
            title={data.description}
            className="mt-1 line-clamp-1 text-[11px] text-muted-foreground"
          >
            {data.description}
          </p>
        )}
      </div>

      {/* Columnas */}
      <div className="divide-y divide-border/50 bg-card">
        {visibleColumns.map((col) => {
          const hasComment = Boolean(col.description?.trim());
          const isColSelected = data.selectedColumn === col.name;
          return (
            <div
              key={col.name}
              title={col.description ?? undefined}
              className={`group/col relative flex h-7 items-center justify-between gap-2 px-3 font-mono text-[11px] transition-colors ${
                isColSelected
                  ? "bg-indigo-50/90 dark:bg-indigo-950/50"
                  : col.isLinked
                    ? accent.rowTint
                    : "hover:bg-muted/40"
              }`}
            >
              <Handle
                type="target"
                position={Position.Left}
                id={`target:left:${col.name}`}
                style={{
                  backgroundColor: col.isLinked || col.isPk ? accentColor : undefined,
                }}
                className={`!-left-1 !size-2 !border-2 !border-card transition-transform ${
                  col.isLinked || col.isPk ? "" : "!bg-slate-300 dark:!bg-slate-600"
                }`}
              />
              <Handle
                type="source"
                position={Position.Left}
                id={`source:left:${col.name}`}
                className="!-left-1 !size-2 !opacity-0"
              />

              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                {col.isPk ? (
                  <KeyRound
                    className="size-3 shrink-0 text-amber-500"
                    aria-label="PK"
                  />
                ) : col.isFk ? (
                  <Link2
                    className={`size-3 shrink-0 ${accent.iconText}`}
                    aria-label="FK"
                  />
                ) : (
                  <span className="inline-block size-3 shrink-0" aria-hidden />
                )}
                <button
                  type="button"
                  onClick={(event) => {
                    event.stopPropagation();
                    data.onSelectColumn?.(data.tableName, col.name);
                  }}
                  className={`nodrag nopan truncate text-left hover:underline ${
                    col.isPk || col.isFk ? "font-semibold text-foreground" : "text-foreground/90"
                  }`}
                >
                  {col.name}
                </button>
                {col.hidden && (
                  <EyeOff
                    className="size-3 shrink-0 text-muted-foreground/80"
                    aria-label="Oculta"
                  />
                )}
              </div>

              <div className="flex shrink-0 items-center gap-1.5">
                <span className="text-[10px] tabular-nums text-muted-foreground">
                  {col.type ?? col.role ?? ""}
                </span>
                <button
                  type="button"
                  onClick={(event) => {
                    event.stopPropagation();
                    data.onSelectColumn?.(data.tableName, col.name);
                  }}
                  aria-label={
                    hasComment ? data.hasCommentLabel(col.name) : data.noCommentLabel(col.name)
                  }
                  title={hasComment ? (col.description ?? undefined) : data.noCommentTitle}
                  className={`nodrag nopan inline-flex size-5 items-center justify-center rounded transition-colors ${
                    hasComment
                      ? "bg-indigo-50 text-[#4F46E5] hover:bg-indigo-100 dark:bg-indigo-950/60 dark:text-cyan-400 dark:hover:bg-indigo-900/70"
                      : "text-muted-foreground/35 hover:bg-muted hover:text-muted-foreground"
                  }`}
                >
                  <MessageSquareText className="size-3" aria-hidden />
                </button>
              </div>

              <Handle
                type="source"
                position={Position.Right}
                id={`source:right:${col.name}`}
                style={{
                  backgroundColor: col.isFk || col.isLinked ? accentColor : undefined,
                }}
                className={`!-right-1 !size-2 !border-2 !border-card transition-transform ${
                  col.isFk || col.isLinked ? "" : "!bg-slate-300 dark:!bg-slate-600"
                }`}
              />
              <Handle
                type="target"
                position={Position.Right}
                id={`target:right:${col.name}`}
                className="!-right-1 !size-2 !opacity-0"
              />
            </div>
          );
        })}
      </div>

      {hiddenCount > 0 && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className={`nodrag nopan w-full border-t border-border/60 bg-muted/30 px-3 py-1.5 text-center text-[11px] font-medium transition-colors hover:bg-muted ${accent.iconText}`}
        >
          {expanded ? data.showLessLabel : data.showMoreLabel(hiddenCount)}
        </button>
      )}
    </div>
  );
}
