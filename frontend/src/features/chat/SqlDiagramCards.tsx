import { Calendar, Database, Filter, Hash, KeyRound, ListOrdered, Sigma, Table2, Type } from "lucide-react";
import { useI18n, type TranslationKey } from "@/lib/i18n";
import type { ColumnUse, DiagramColumn, DiagramTable, SqlDiagram } from "./types";

const USE_LABEL: Record<Exclude<ColumnUse, "aggregate">, TranslationKey> = {
  select: "chat.sqlDiagram.use.select",
  join: "chat.sqlDiagram.use.join",
  filter: "chat.sqlDiagram.use.filter",
  group: "chat.sqlDiagram.use.group",
  order: "chat.sqlDiagram.use.order",
};

function ColumnIcon({ column }: { column: DiagramColumn }) {
  const type = (column.type ?? "").toLowerCase();
  const className = "size-3.5 shrink-0";
  if (column.key) return <KeyRound aria-hidden className={`${className} text-amber-500`} />;
  if (column.aggregate) return <Sigma aria-hidden className={`${className} text-primary`} />;
  if (/date|time/.test(type)) return <Calendar aria-hidden className={`${className} text-muted-foreground`} />;
  if (/int|num|dec|real|float|double|money/.test(type))
    return <Hash aria-hidden className={`${className} text-muted-foreground`} />;
  return <Type aria-hidden className={`${className} text-muted-foreground`} />;
}

export function TableCard({ table, joined }: { table: DiagramTable; joined: string[] }) {
  const { t } = useI18n();
  return (
    <div
      className="rounded-xl border bg-card text-card-foreground shadow-sm"
    >
      <div className="relative flex items-center gap-2 rounded-t-xl border-b bg-muted/60 px-3 py-2">
        <Database aria-hidden className="size-4 shrink-0 text-primary" />
        <span className="min-w-0 truncate text-sm font-semibold">{table.name}</span>
        {table.alias && (
          <span className="shrink-0 font-mono text-xs text-muted-foreground">AS {table.alias}</span>
        )}
      </div>
      <ul>
        {(table.columns ?? []).map((column) => {
          const isJoined = joined.includes(column.name);
          const chips = (column.uses ?? []).filter(
            (use): use is Exclude<ColumnUse, "aggregate"> => use !== "aggregate" && use !== "select",
          );
          return (
            <li
              key={column.name}
              data-port={column.name}
              className={`relative flex flex-col gap-1 border-b px-3 py-1.5 last:border-0 ${
                isJoined ? "bg-primary/5" : ""
              }`}
            >
              <div className="flex items-center gap-2 font-mono text-xs">
                <ColumnIcon column={column} />
                <span className={`min-w-0 truncate ${column.key ? "font-semibold" : ""}`}>{column.name}</span>
                {column.type && (
                  <span className="ml-auto shrink-0 text-[11px] text-muted-foreground">{column.type}</span>
                )}
              </div>
              {(column.aggregate || column.alias || chips.length > 0) && (
                <div className="flex flex-wrap gap-1 pl-5">
                  {column.aggregate ? (
                    <span className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] text-foreground">
                      {column.aggregate}() → {column.alias ?? column.name}
                    </span>
                  ) : (
                    column.alias && (
                      <span className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] text-foreground">
                        AS {column.alias}
                      </span>
                    )
                  )}
                  {chips.map((use) => (
                    <span
                      key={use}
                      className="rounded border px-1.5 py-0.5 text-[10px] text-muted-foreground"
                    >
                      {t(USE_LABEL[use])}
                    </span>
                  ))}
                </div>
              )}
            </li>
          );
        })}
      </ul>
      {(table.other_columns ?? 0) > 0 && (
        <p className="border-t px-3 py-1.5 text-[11px] text-muted-foreground">
          {t("chat.sqlDiagram.unused", { count: table.other_columns ?? 0 })}
        </p>
      )}
    </div>
  );
}

function Section({ icon, title, items }: { icon: React.ReactNode; title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <div className="flex flex-col gap-1">
      <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
        {icon}
        {title}
      </p>
      <ul className="flex flex-col gap-0.5">
        {items.map((item) => (
          <li key={item} className="break-words font-mono text-xs">
            {item}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function StepsCard({ diagram }: { diagram: SqlDiagram }) {
  const { t } = useI18n();
  return (
    <div
      className="flex flex-col gap-2.5 rounded-xl border bg-card p-3 text-card-foreground shadow-sm"
    >
      <p className="text-sm font-semibold">{t("chat.sqlDiagram.steps")}</p>
      <Section
        icon={<Filter aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.filters")}
        items={diagram.filters ?? []}
      />
      <Section
        icon={<Table2 aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.groupBy")}
        items={diagram.group_by ?? []}
      />
      <Section
        icon={<ListOrdered aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.orderBy")}
        items={diagram.order_by ?? []}
      />
      {diagram.limit != null && (
        <p className="text-xs">
          <span className="font-semibold">{t("chat.sqlDiagram.limit")}:</span>{" "}
          {t("chat.sqlDiagram.limitRows", { count: diagram.limit })}
        </p>
      )}
    </div>
  );
}

export function ResultCard({ diagram }: { diagram: SqlDiagram }) {
  const { t } = useI18n();
  const outputs = diagram.outputs ?? [];
  return (
    <div
      className="flex flex-col gap-2 rounded-xl border-2 border-primary/40 bg-card p-3 text-card-foreground shadow-sm"
    >
      <p className="flex items-center gap-1.5 text-sm font-semibold">
        <Table2 aria-hidden className="size-4 text-primary" />
        {t("chat.sqlDiagram.result")}
      </p>
      <ul className="flex flex-col gap-1">
        {outputs.map((output) => (
          <li key={output.name} className="flex flex-col">
            <span className="break-words text-xs font-medium">{output.name}</span>
            {output.expression !== output.name && (
              <span className="break-words font-mono text-[10px] text-muted-foreground">
                ← {output.expression}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
