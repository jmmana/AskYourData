import { MiniMap, Panel } from "@xyflow/react";
import { Map as MapIcon } from "lucide-react";
import { useState } from "react";
import { useI18n } from "@/lib/i18n";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";

interface DiagramMinimapProps {
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  isDark: boolean;
}

/** Minimapa del diagrama y el botón que lo abre. */
export function DiagramMinimap({ tableAccentMap, isDark }: DiagramMinimapProps) {
  const { t } = useI18n();
  const [minimapOpen, setMinimapOpen] = useState(false);
  return (
    <>
      {minimapOpen && (
        <MiniMap
          position="bottom-right"
          pannable
          zoomable
          nodeStrokeWidth={2}
          nodeColor={(node) => {
            const accent = tableAccentMap.get(node.id);
            if (!accent) return isDark ? "#334155" : "#E2E8F0";
            return isDark ? accent.strokeDark : accent.strokeLight;
          }}
          maskColor={isDark ? "rgba(2, 6, 23, 0.72)" : "rgba(248, 250, 252, 0.72)"}
          className="!mb-14 !mr-3 !rounded-lg !border !border-border !bg-card/95 !shadow-md"
        />
      )}

      <Panel position="bottom-right" className="!m-3">
        <button
          type="button"
          onClick={() => setMinimapOpen((prev) => !prev)}
          aria-label={t("chat.diagramMinimapToggle")}
          aria-expanded={minimapOpen}
          title={t("chat.diagramMinimapToggle")}
          className={`inline-flex size-9 items-center justify-center rounded-lg border border-border shadow-sm backdrop-blur-sm transition-colors ${
            minimapOpen
              ? "bg-[#4F46E5] text-white"
              : "bg-card/95 text-foreground hover:bg-muted"
          }`}
        >
          <MapIcon className="size-4" aria-hidden />
        </button>
      </Panel>
    </>
  );
}
