import { Database } from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { CodeViewer } from "@/components/ui/code-viewer";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { useI18n } from "@/lib/i18n";
import type { SqlData } from "./types";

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

/** Icono «SQL» en la respuesta; abre un modal con la consulta, sus insignias y Copiar. */
export function SqlDialog({ sql }: { sql: SqlData }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [trigger, setTrigger] = useState<HTMLButtonElement | null>(null);
  const dialect = DIALECT_LABELS[sql.dialect.toLowerCase()] ?? sql.dialect;

  return (
    <>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogTrigger asChild>
          <button
            ref={setTrigger}
            type="button"
            aria-label={t("chat.showSql")}
            className="inline-flex w-fit items-center gap-1.5 rounded-md border bg-card px-2.5 py-1 text-sm font-medium text-foreground hover:bg-muted"
          >
            <Database className="size-4" aria-hidden />
            SQL
          </button>
        </DialogTrigger>
        <DialogContent
          className="max-w-3xl"
          container={portalContainer(trigger)}
          closeLabel={t("chat.close")}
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
          <CodeViewer code={sql.sql} language="sql" dialect={sql.dialect} copy />
        </DialogContent>
      </Dialog>
    </>
  );
}
