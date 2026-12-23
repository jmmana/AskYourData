import { useQueryClient } from "@tanstack/react-query";
import { Bookmark, Database, GitFork, Maximize2, MessageSquare, Minimize2, X } from "lucide-react";
import { useState } from "react";
import { SchemaFlowDiagram } from "@/components/SchemaFlowDiagram";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { saveSemanticDiagramAnnotations } from "@/features/chat/api";
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import { useI18n } from "@/lib/i18n";
import type { Target } from "./api";
import { NotesPanel } from "./NotesPanel";
import { SavedDiagrams } from "./SavedDiagrams";

interface Props {
  datasourceId: string;
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  onAskTable: (table: string) => void;
  onClose: () => void;
}

const PANELS = [
  ["notes", MessageSquare],
  ["saved", Bookmark],
] as const;

/** Diagrama del modelo con sus notas, comentarios y disposiciones guardadas (administradores). */
export function DiagramDialog({ datasourceId, tables, relationships, onAskTable, onClose }: Props) {
  const { t } = useI18n();
  const queryClient = useQueryClient();
  const [fullscreen, setFullscreen] = useState(false);
  const [panel, setPanel] = useState<"notes" | "saved" | null>(null);
  const [target, setTarget] = useState<Target | null>(null);
  const [applied, setApplied] = useState(0);
  const FullscreenIcon = fullscreen ? Minimize2 : Maximize2;
  const fullscreenLabel = t(fullscreen ? "chat.diagramExitFullscreen" : "chat.diagramFullscreen");

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        className={
          fullscreen
            ? "left-0 top-0 flex h-dvh w-screen max-w-none translate-x-0 translate-y-0 flex-col gap-0 overflow-hidden rounded-none border-0 p-0"
            : "flex h-[90vh] w-[96vw] max-w-[1640px] flex-col gap-0 overflow-hidden p-0"
        }
      >
        <div className="flex shrink-0 items-center justify-between gap-2 border-b bg-card px-5 py-3 pr-12 sm:gap-4">
          <DialogHeader className="min-w-0 gap-0.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <GitFork className="size-4 shrink-0 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
              <DialogTitle className="text-base">{t("chat.diagramTitle")}</DialogTitle>
              {tables.length > 0 && (
                <span className="text-xs text-muted-foreground">
                  ·{" "}
                  {t("chat.diagramStats", {
                    tables: tables.length,
                    relations: relationships.length,
                  })}
                </span>
              )}
            </div>
            <DialogDescription className="truncate text-xs">
              {t("chat.diagramDesc")}
            </DialogDescription>
          </DialogHeader>
          <div className="flex shrink-0 gap-1.5">
            {tables.length > 0 &&
              PANELS.map(([name, Icon]) => (
                <Button
                  key={name}
                  type="button"
                  variant={panel === name ? "secondary" : "outline"}
                  size="sm"
                  aria-pressed={panel === name}
                  aria-label={t(`diagrams.${name}Panel`)}
                  title={t(`diagrams.${name}Panel`)}
                  onClick={() => setPanel(panel === name ? null : name)}
                >
                  <Icon className="size-3.5" aria-hidden />
                  <span className="hidden lg:inline">{t(`diagrams.${name}Panel`)}</span>
                </Button>
              ))}
            <Button
              type="button"
              variant="outline"
              size="sm"
              aria-label={fullscreenLabel}
              title={fullscreenLabel}
              onClick={() => setFullscreen((prev) => !prev)}
            >
              <FullscreenIcon className="size-3.5" aria-hidden />
              <span className="hidden lg:inline">{fullscreenLabel}</span>
            </Button>
          </div>
        </div>

        <div className="relative flex min-h-0 flex-1 overflow-hidden bg-background">
          <div className="min-w-0 flex-1">
            {tables.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center gap-2 p-6 text-center">
                <Database className="size-8 text-muted-foreground/60" aria-hidden />
                <p className="text-sm text-muted-foreground">{t("chat.diagramEmpty")}</p>
              </div>
            ) : (
              <SchemaFlowDiagram
                key={applied}
                tables={tables}
                relationships={relationships}
                storageKey={datasourceId}
                onSelect={setTarget}
                onSaveTableAnnotations={async (payload) => {
                  await saveSemanticDiagramAnnotations(datasourceId, payload);
                  for (const key of ["chat-semantic", "semantic"])
                    void queryClient.invalidateQueries({ queryKey: [key, datasourceId] });
                }}
                onAskTable={onAskTable}
              />
            )}
          </div>
          {panel && (
            <aside
              aria-label={t(`diagrams.${panel}Panel`)}
              className="absolute inset-0 z-20 overflow-y-auto border-l bg-background p-4 md:static md:w-80 md:shrink-0"
            >
              <div className="mb-3 flex items-center justify-between gap-2">
                <h2 className="text-sm font-semibold">{t(`diagrams.${panel}Panel`)}</h2>
                <Button
                  variant="ghost"
                  size="icon"
                  aria-label={t("diagrams.closePanel")}
                  onClick={() => setPanel(null)}
                >
                  <X aria-hidden />
                </Button>
              </div>
              {panel === "notes" ? (
                <NotesPanel
                  datasourceId={datasourceId}
                  tables={tables}
                  relationships={relationships}
                  target={target}
                  onTargetChange={setTarget}
                />
              ) : (
                <SavedDiagrams
                  datasourceId={datasourceId}
                  tables={tables.map(({ name }) => name)}
                  onApplied={() => setApplied((count) => count + 1)}
                />
              )}
            </aside>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
