import { Panel } from "@xyflow/react";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, RotateCcw, X } from "lucide-react";
import { useI18n } from "@/lib/i18n";
import type { EdgeSideChoice, SelectedEdge } from "./types";

interface EdgePanelProps {
  edge: SelectedEdge | null;
  onUpdateSide: (
    relKey: string,
    end: "sourceSide" | "targetSide",
    choice: EdgeSideChoice,
  ) => void;
  onResetPath: (relKey: string) => void;
  onClose: () => void;
}

/** Barra inferior: los lados de la conexión elegida o, sin ninguna, una guía breve. */
export function EdgePanel({ edge, onUpdateSide, onResetPath, onClose }: EdgePanelProps) {
  const { t } = useI18n();
  const sideOptions: Array<{
    value: EdgeSideChoice;
    label: string;
    Icon: typeof ArrowUp | null;
  }> = [
    { value: "auto", label: t("chat.diagramEdgeSideAuto"), Icon: null },
    { value: "top", label: t("chat.diagramEdgeSideTop"), Icon: ArrowUp },
    { value: "bottom", label: t("chat.diagramEdgeSideBottom"), Icon: ArrowDown },
    { value: "left", label: t("chat.diagramEdgeSideLeft"), Icon: ArrowLeft },
    { value: "right", label: t("chat.diagramEdgeSideRight"), Icon: ArrowRight },
  ];

  return (
    <Panel position="bottom-center" className="!mb-3">
      {edge ? (
        <div className="flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card/95 px-4 py-2 shadow-md backdrop-blur-sm">
          <div className="flex items-center gap-2">
            <span
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: edge.sourceColor }}
              aria-hidden
            />
            <span className="font-mono text-xs font-semibold text-foreground">
              {edge.fromText} → {edge.toText}
            </span>
            <span
              className="inline-block size-2.5 rounded-full"
              style={{ backgroundColor: edge.targetColor }}
              aria-hidden
            />
          </div>

          <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />

          <div className="flex items-center gap-1">
            <span className="mr-1 text-[11px] font-medium text-muted-foreground">
              {t("chat.diagramEdgeFrom")}:
            </span>
            {sideOptions.map(({ value, label, Icon }) => {
              const active = edge.sourceSide === value;
              return (
                <button
                  key={`src-${value}`}
                  type="button"
                  aria-label={`${t("chat.diagramEdgeFrom")}: ${label}`}
                  aria-pressed={active}
                  title={label}
                  onClick={() =>
                    onUpdateSide(edge.relKey, "sourceSide", value)
                  }
                  className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? "bg-[#4F46E5] text-white"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground"
                  }`}
                >
                  {Icon && <Icon className="size-3" aria-hidden />}
                  <span>{value === "auto" ? label : ""}</span>
                  {value !== "auto" && <span className="hidden md:inline">{label}</span>}
                </button>
              );
            })}
          </div>

          <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />

          <div className="flex items-center gap-1">
            <span className="mr-1 text-[11px] font-medium text-muted-foreground">
              {t("chat.diagramEdgeTo")}:
            </span>
            {sideOptions.map(({ value, label, Icon }) => {
              const active = edge.targetSide === value;
              return (
                <button
                  key={`tgt-${value}`}
                  type="button"
                  aria-label={`${t("chat.diagramEdgeTo")}: ${label}`}
                  aria-pressed={active}
                  title={label}
                  onClick={() =>
                    onUpdateSide(edge.relKey, "targetSide", value)
                  }
                  className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? "bg-[#4F46E5] text-white"
                      : "text-muted-foreground hover:bg-muted hover:text-foreground"
                  }`}
                >
                  {Icon && <Icon className="size-3" aria-hidden />}
                  <span>{value === "auto" ? label : ""}</span>
                  {value !== "auto" && <span className="hidden md:inline">{label}</span>}
                </button>
              );
            })}
          </div>

          {edge.hasCustomWaypoint && (
            <>
              <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />
              <button
                type="button"
                onClick={() => onResetPath(edge.relKey)}
                className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-muted whitespace-nowrap shrink-0"
              >
                <RotateCcw className="size-3" aria-hidden />
                <span>{t("chat.diagramEdgeResetPath")}</span>
              </button>
            </>
          )}

          <span className="hidden text-[11px] text-muted-foreground xl:inline">
            {t("chat.diagramEdgeMoveHint")}
          </span>

          <button
            type="button"
            onClick={onClose}
            aria-label="Cerrar selector de conexión"
            className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
          >
            <X className="size-3.5" aria-hidden />
          </button>
        </div>
      ) : (
        <div className="hidden items-center gap-2 rounded-lg border border-border/70 bg-card/85 px-3 py-1 text-[11px] text-muted-foreground shadow-2xs backdrop-blur-sm md:flex">
          <span>{t("chat.diagramFlowLegend")}</span>
          <span aria-hidden>·</span>
          <span>{t("chat.diagramSelectHint")}</span>
        </div>
      )}
    </Panel>
  );
}
