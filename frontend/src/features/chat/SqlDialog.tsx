import { Database, Workflow } from "lucide-react";
import { Suspense, useRef, useState, type ComponentType, type ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { CodeViewer } from "@/components/ui/code-viewer";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useI18n } from "@/lib/i18n";
import type { SqlData, SqlDiagram } from "./types";

export type SqlTab = "diagram" | "sql";

/** Pestañas «Diagrama» y «SQL»; las pone la app (ver `SqlTabs`), el widget embebido no. */
export interface DiagramTabsProps {
  diagram: SqlDiagram;
  code: ReactNode;
  tab: SqlTab;
  onTabChange: (tab: SqlTab) => void;
}

const DIALECT_LABELS: Record<string, string> = {
  sqlite: "SQLite",
  postgres: "PostgreSQL",
  postgresql: "PostgreSQL",
  mysql: "MySQL",
  mariadb: "MariaDB",
  mssql: "SQL Server",
  sqlserver: "SQL Server",
  tsql: "SQL Server",
};

type Tab = SqlTab;

const buttonClass =
  "inline-flex w-fit items-center gap-1.5 rounded-md border bg-card px-2.5 py-1 text-sm font-medium text-foreground hover:bg-muted";

/**
 * Dentro del Shadow DOM del chat embebido el modal debe montarse en esa raíz (hereda los tokens
 * y los estilos); en la app normal Radix usa `document.body`.
 */
function portalContainer(node: HTMLElement | null): HTMLElement | null {
  const root = node?.getRootNode();
  if (root instanceof ShadowRoot) {
    return root.querySelector<HTMLElement>(".askyourdata-root") ?? null;
  }
  return null;
}

/**
 * Botones «SQL» y «Diagrama» bajo la respuesta. Los dos abren el mismo modal: la consulta con
 * sus insignias y Copiar, y el diagrama de tablas, uniones y pasos de esa consulta.
 */
export function SqlDialog({
  sql,
  DiagramTabs,
}: {
  sql: SqlData;
  /**
   * Con él aparece «Diagrama» junto a «SQL». Lo inyecta la app (carga a demanda React Flow); este
   * archivo no lo importa para que el widget embebido no dependa de React Flow.
   */
  DiagramTabs?: ComponentType<DiagramTabsProps>;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<Tab>("sql");
  const [anchor, setAnchor] = useState<HTMLButtonElement | null>(null);
  const opener = useRef<HTMLButtonElement | null>(null);
  const dialect = DIALECT_LABELS[sql.dialect.toLowerCase()] ?? sql.dialect;
  const diagram = DiagramTabs && sql.diagram && sql.diagram.tables.length > 0 ? sql.diagram : null;

  function show(next: Tab, button: HTMLButtonElement) {
    opener.current = button;
    setTab(next);
    setOpen(true);
  }

  const code = <CodeViewer code={sql.sql} language="sql" dialect={sql.dialect} copy />;

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <button
          ref={setAnchor}
          type="button"
          aria-label={t("chat.showSql")}
          aria-haspopup="dialog"
          className={buttonClass}
          onClick={(event) => show("sql", event.currentTarget)}
        >
          <Database className="size-4" aria-hidden />
          SQL
        </button>
        {diagram && (
          <button
            type="button"
            aria-label={t("chat.showDiagram")}
            aria-haspopup="dialog"
            className={buttonClass}
            onClick={(event) => show("diagram", event.currentTarget)}
          >
            <Workflow className="size-4 text-primary" aria-hidden />
            {t("chat.sqlDiagram.button")}
          </button>
        )}
      </div>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent
          className={diagram ? "max-w-7xl" : "max-w-3xl"}
          container={portalContainer(anchor)}
          closeLabel={t("chat.close")}
          onCloseAutoFocus={(event) => {
            // Sin `DialogTrigger`, el foco vuelve al botón que abrió el modal.
            event.preventDefault();
            opener.current?.focus();
          }}
        >
          <DialogHeader>
            <DialogTitle>{t("chat.sqlQuery")}</DialogTitle>
            <DialogDescription className="sr-only">{t("chat.sqlQuery")}</DialogDescription>
          </DialogHeader>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="outline">{dialect}</Badge>
            <Badge variant="secondary">
              {sql.origin === "catalog" ? t("chat.originCatalog") : t("chat.originAi")}
            </Badge>
            {sql.summary_table && (
              <Badge variant="outline">{t("chat.summaryTable", { name: sql.summary_table })}</Badge>
            )}
            {sql.filters_applied.length > 0 && (
              <Badge variant="accent">{t("chat.roleFilter")}</Badge>
            )}
            <Badge variant="outline">{t("chat.readOnly")}</Badge>
          </div>
          {diagram && DiagramTabs ? (
            <Suspense
              fallback={
                <p className="h-[calc(90dvh-14rem)] min-h-64 text-sm text-muted-foreground">{t("chat.sqlDiagram.loading")}</p>
              }
            >
              <DiagramTabs diagram={diagram} code={code} tab={tab} onTabChange={setTab} />
            </Suspense>
          ) : (
            code
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
