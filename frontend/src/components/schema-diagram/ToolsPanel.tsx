import { Panel } from "@xyflow/react";
import {
  Check,
  Download,
  LayoutGrid,
  Maximize2,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Workflow,
} from "lucide-react";
import { useState } from "react";
import type { LayoutMode } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";

interface ToolsPanelProps {
  layoutMode: LayoutMode;
  animatedEdges: boolean;
  exportSaved: boolean;
  onSelectLayout: (mode: LayoutMode) => void;
  onToggleAnimated: () => void;
  onReset: () => void;
  onFit: () => void;
  onExport: () => void;
}

/** Herramientas del diagrama, ocultas por defecto detrás de un icono. */
export function ToolsPanel({
  layoutMode,
  animatedEdges,
  exportSaved,
  onSelectLayout,
  onToggleAnimated,
  onReset,
  onFit,
  onExport,
}: ToolsPanelProps) {
  const { t } = useI18n();
  const [toolbarOpen, setToolbarOpen] = useState(false);
  return (
    <Panel position="top-right" className="!m-3">
      <div className="flex flex-col items-end gap-2">
        <button
          type="button"
          onClick={() => setToolbarOpen((prev) => !prev)}
          aria-label={t("chat.diagramToolsToggle")}
          aria-expanded={toolbarOpen}
          title={t("chat.diagramToolsToggle")}
          className={`inline-flex size-9 items-center justify-center rounded-lg border border-border shadow-sm backdrop-blur-sm transition-colors ${
            toolbarOpen
              ? "bg-[#4F46E5] text-white"
              : "bg-card/95 text-foreground hover:bg-muted"
          }`}
        >
          <SlidersHorizontal className="size-4" aria-hidden />
        </button>

        {toolbarOpen && (
          <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-lg border border-border bg-card/95 p-1.5 shadow-md backdrop-blur-sm">
            <button
              type="button"
              onClick={() => onSelectLayout("flow")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                layoutMode === "flow"
                  ? "bg-[#4F46E5] text-white"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
            >
              <Workflow className="size-3.5" aria-hidden />
              <span>{t("chat.diagramLayoutFlow")}</span>
            </button>
            <button
              type="button"
              onClick={() => onSelectLayout("grid")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                layoutMode === "grid"
                  ? "bg-[#4F46E5] text-white"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
            >
              <LayoutGrid className="size-3.5" aria-hidden />
              <span>{t("chat.diagramLayoutGrid")}</span>
            </button>

            <span className="mx-0.5 h-4 w-px bg-border" aria-hidden />

            <button
              type="button"
              onClick={onToggleAnimated}
              aria-pressed={animatedEdges}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                animatedEdges
                  ? "bg-indigo-50 text-[#4F46E5] dark:bg-indigo-950/60 dark:text-cyan-300"
                  : "text-muted-foreground hover:bg-muted hover:text-foreground"
              }`}
            >
              <Sparkles className="size-3.5" aria-hidden />
              <span>{t("chat.diagramAnimated")}</span>
            </button>

            <button
              type="button"
              onClick={onReset}
              title={t("chat.diagramReset")}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
            >
              <RotateCcw className="size-3.5" aria-hidden />
              <span>{t("chat.diagramReset")}</span>
            </button>

            <button
              type="button"
              onClick={onFit}
              title={t("chat.diagramFit")}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
            >
              <Maximize2 className="size-3.5" aria-hidden />
              <span>{t("chat.diagramFit")}</span>
            </button>

            <span className="mx-0.5 h-4 w-px bg-border" aria-hidden />

            <button
              type="button"
              onClick={onExport}
              title={t("chat.diagramExportPng")}
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-emerald-700 whitespace-nowrap shrink-0"
            >
              {exportSaved ? (
                <>
                  <Check className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramExportSuccess")}</span>
                </>
              ) : (
                <>
                  <Download className="size-3.5" aria-hidden />
                  <span>{t("chat.diagramExportPng")}</span>
                </>
              )}
            </button>
          </div>
        )}
      </div>
    </Panel>
  );
}
