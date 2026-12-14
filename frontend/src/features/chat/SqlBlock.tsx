import { Check, Code2, Copy, Eye } from "lucide-react";
import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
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

const KEYWORDS = new Set(
  (
    "select from where group by order having limit offset join left right inner outer full cross " +
    "on as and or not in is null like between case when then else end union all distinct with " +
    "asc desc top over partition exists"
  ).split(" "),
);

const TOKEN =
  /(--[^\n]*|\/\*[\s\S]*?\*\/)|('(?:[^']|'')*')|(\b\d+(?:\.\d+)?\b)|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g;

function highlight(sql: string) {
  const nodes: React.ReactNode[] = [];
  let last = 0;
  for (const match of sql.matchAll(TOKEN)) {
    const start = match.index;
    if (start > last) nodes.push(sql.slice(last, start));
    const [text, comment, string, number, word] = match;
    let className: string | null = null;
    if (comment) className = "text-muted-foreground italic";
    else if (string) className = "text-accent-foreground";
    else if (number) className = "text-foreground underline decoration-dotted";
    else if (word && KEYWORDS.has(word.toLowerCase())) className = "font-semibold text-primary";
    nodes.push(
      className ? (
        <span key={start} className={className}>
          {text}
        </span>
      ) : (
        text
      ),
    );
    last = start + text.length;
  }
  if (last < sql.length) nodes.push(sql.slice(last));
  return nodes;
}

interface SqlBlockProps {
  sql: SqlData;
  streaming?: boolean;
}

export function SqlBlock({ sql, streaming = false }: SqlBlockProps) {
  const { t } = useI18n();
  const [modalOpen, setModalOpen] = useState(false);
  const [copied, setCopied] = useState(false);
  // El formateador pesa bastante: se descarga aparte y mientras tanto se muestra el SQL tal cual.
  const [formattedFor, setFormattedFor] = useState<{ source: string; text: string } | null>(null);
  useEffect(() => {
    let cancelled = false;
    void import("./formatSql").then(({ formatSql }) => {
      if (!cancelled) {
        setFormattedFor({ source: sql.sql, text: formatSql(sql.sql, sql.dialect) });
      }
    });
    return () => {
      cancelled = true;
    };
  }, [sql.sql, sql.dialect]);
  const formatted = formattedFor?.source === sql.sql ? formattedFor.text : sql.sql;
  const dialect = DIALECT_LABELS[sql.dialect.toLowerCase()] ?? sql.dialect;

  async function copy() {
    try {
      await navigator.clipboard.writeText(formatted);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  return (
    <section aria-label={t("chat.sqlQuery")} className="rounded-xl border bg-card shadow-2xs">
      <div className="flex flex-wrap items-center gap-2 px-3 py-2">
        <button
          type="button"
          onClick={() => setModalOpen(true)}
          className="inline-flex items-center gap-2 rounded-lg px-1.5 py-1 text-left text-sm font-medium text-foreground transition-colors hover:bg-muted"
        >
          <span
            className={`flex size-6 items-center justify-center rounded-md bg-indigo-50 text-indigo-600 dark:bg-indigo-950/60 dark:text-indigo-300 ${
              streaming ? "animate-pulse motion-reduce:animate-none" : ""
            }`}
          >
            <Code2 className="size-3.5" aria-hidden />
          </span>
          <span>{t("chat.sqlGenerated")}</span>
          <span className="inline-flex items-center gap-1 text-xs font-normal text-muted-foreground">
            <Eye className="size-3.5" aria-hidden />
            {t("chat.sqlViewHint")}
          </span>
        </button>

        <Badge variant="outline">{dialect}</Badge>
        <Badge variant="secondary">
          {sql.origin === "catalog" ? t("chat.originCatalog") : t("chat.originAi")}
        </Badge>
        {sql.summary_table && (
          <Badge variant="outline">{t("chat.summaryTable", { name: sql.summary_table })}</Badge>
        )}
        {sql.filters_applied.length > 0 && <Badge variant="accent">{t("chat.roleFilter")}</Badge>}
        <Badge variant="outline">{t("chat.readOnly")}</Badge>

        <Button variant="ghost" size="sm" className="ml-auto" onClick={() => void copy()}>
          {copied ? <Check aria-hidden /> : <Copy aria-hidden />}
          {copied ? t("chat.copied") : t("chat.copy")}
        </Button>
      </div>

      {modalOpen && (
        <Dialog open={modalOpen} onOpenChange={setModalOpen}>
          <DialogContent className="flex max-h-[85vh] w-[94vw] max-w-3xl flex-col gap-0 overflow-hidden p-0">
            <div className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b bg-card px-5 py-3.5 pr-12">
              <DialogHeader className="min-w-0 gap-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Code2 className="size-4 shrink-0 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
                  <DialogTitle className="text-base">{t("chat.sqlGenerated")}</DialogTitle>
                  <Badge variant="outline">{dialect}</Badge>
                  <Badge variant="secondary">
                    {sql.origin === "catalog" ? t("chat.originCatalog") : t("chat.originAi")}
                  </Badge>
                  <Badge variant="outline">{t("chat.readOnly")}</Badge>
                </div>
                <DialogDescription className="text-xs">{t("chat.sqlModalDesc")}</DialogDescription>
              </DialogHeader>

              <Button type="button" variant="outline" size="sm" onClick={() => void copy()}>
                {copied ? <Check aria-hidden className="size-4" /> : <Copy aria-hidden className="size-4" />}
                {copied ? t("chat.copied") : t("chat.copy")}
              </Button>
            </div>

            {(sql.metric || sql.period || sql.summary_table || sql.filters_applied.length > 0) && (
              <div className="flex shrink-0 flex-wrap gap-3 border-b bg-muted/25 px-5 py-2.5 text-xs">
                {sql.metric && (
                  <div>
                    <span className="font-medium text-foreground">{t("chat.sqlMetric")}: </span>
                    <span className="font-mono text-muted-foreground">{sql.metric}</span>
                  </div>
                )}
                {sql.period && (
                  <div>
                    <span className="font-medium text-foreground">{t("chat.sqlPeriod")}: </span>
                    <span className="text-muted-foreground">
                      {sql.period.label} ({sql.period.start} → {sql.period.end_exclusive})
                    </span>
                  </div>
                )}
                {sql.summary_table && (
                  <div>
                    <Badge variant="outline">{t("chat.summaryTable", { name: sql.summary_table })}</Badge>
                  </div>
                )}
                {sql.filters_applied.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-medium text-foreground">{t("chat.sqlFiltersApplied")}:</span>
                    {sql.filters_applied.map((f, idx) => (
                      <code key={idx} className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px]">
                        {f}
                      </code>
                    ))}
                  </div>
                )}
              </div>
            )}

            <div className="min-h-0 flex-1 overflow-auto bg-background p-5">
              <pre className="overflow-x-auto rounded-lg border bg-muted/35 p-4 font-mono text-sm leading-relaxed">
                <code>{highlight(formatted)}</code>
              </pre>
            </div>
          </DialogContent>
        </Dialog>
      )}
    </section>
  );
}
