import { BarChart3, Download, Table2, TrendingUp } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import type { ReactNode } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useI18n, type TranslationKey } from "@/lib/i18n";
import type { ResultData, SqlData } from "../types";
import { downloadCsv } from "./csv";
import { DEFAULT_LOCALE } from "./format";
import { downloadXlsx } from "./xlsx";
import { KpiCard } from "./KpiCard";
import { ResultTable } from "./ResultTable";
import { detectShape } from "./shape";
import type { ViewKind } from "./shape";

// La librería de gráficos pesa más que todo el resto: se descarga solo cuando hay un gráfico.
const ResultChart = lazy(() =>
  import("./ResultChart").then((module) => ({ default: module.ResultChart })),
);

interface ResultViewProps {
  result: ResultData;
  sql?: SqlData | null;
  /** Etiqueta de la métrica por nombre de columna, del modelo semántico. */
  metricLabels?: Record<string, string>;
  locale?: string;
  currency?: string | null;
}

const VIEW_LABEL: Record<ViewKind, { key: TranslationKey; icon: ReactNode }> = {
  kpi: { key: "chat.view.kpi", icon: <TrendingUp aria-hidden className="size-4" /> },
  line: { key: "chat.view.line", icon: <TrendingUp aria-hidden className="size-4" /> },
  bar: { key: "chat.view.bar", icon: <BarChart3 aria-hidden className="size-4" /> },
  table: { key: "chat.view.table", icon: <Table2 aria-hidden className="size-4" /> },
};

export function ResultView({
  result,
  sql,
  metricLabels = {},
  locale = DEFAULT_LOCALE,
  currency,
}: ResultViewProps) {
  const { t } = useI18n();
  const shape = detectShape(result);
  const [chosen, setChosen] = useState<ViewKind | null>(null);
  const [tableChoice, setTableChoice] = useState<boolean | null>(null);
  const primaries = shape.available.filter(
    (kind): kind is Exclude<ViewKind, "table"> => kind !== "table",
  );
  const hasPrimary = primaries.length > 0;
  const view: ViewKind = hasPrimary
    ? chosen && (primaries as ViewKind[]).includes(chosen)
      ? chosen
      : shape.auto
    : "table";
  // La tabla acompaña al gráfico por defecto; con la tarjeta (una sola fila) es opcional.
  const showTable = !hasPrimary || (tableChoice ?? view !== "kpi");
  const options = { locale, currency };

  if (result.rows.length === 0) {
    return <p className="text-sm text-muted-foreground">{t("chat.noRows")}</p>;
  }

  const current = shape.comparison?.current ?? shape.measureIndexes[0] ?? 0;
  const metricName = result.columns[current];

  return (
    <section aria-label={t("chat.resultAria")} className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        {primaries.length > 1 && (
          <div role="group" aria-label={t("chat.resultViewAria")} className="flex gap-1">
            {primaries.map((kind) => (
              <Button
                key={kind}
                size="sm"
                variant={kind === view ? "default" : "outline"}
                aria-pressed={kind === view}
                onClick={() => setChosen(kind)}
              >
                {VIEW_LABEL[kind].icon}
                {t(VIEW_LABEL[kind].key)}
              </Button>
            ))}
          </div>
        )}
        {hasPrimary && shape.available.includes("table") && (
          <Button
            size="sm"
            variant={showTable ? "default" : "outline"}
            aria-pressed={showTable}
            onClick={() => setTableChoice(!showTable)}
          >
            {VIEW_LABEL.table.icon}
            {t(VIEW_LABEL.table.key)}
          </Button>
        )}
        <Button size="sm" variant="outline" className="ml-auto" onClick={() => downloadCsv(result)}>
          <Download aria-hidden className="size-4" />
          {t("chat.exportCsv")}
        </Button>
        <Button size="sm" variant="outline" onClick={() => void downloadXlsx(result)}>
          <Download aria-hidden className="size-4" />
          {t("chat.exportXlsx")}
        </Button>
      </div>

      {shape.constants.length > 0 && (
        <p className="text-sm text-muted-foreground">
          {shape.constants.map((c) => `${result.columns[c.index]}: ${c.value}`).join(" · ")}
        </p>
      )}

      {view === "kpi" && (
        <KpiCard
          label={(sql?.metric && metricLabels[sql.metric]) || metricLabels[metricName] || metricName}
          period={sql?.period?.label}
          value={result.rows[0][current]}
          previous={shape.comparison ? result.rows[0][shape.comparison.previous] : undefined}
          {...options}
        />
      )}
      {(view === "line" || view === "bar") && (
        <Suspense
          fallback={<div role="status" aria-label={t("chat.loadingChart")} className="h-72" />}
        >
          <ResultChart result={result} shape={shape} kind={view} {...options} />
        </Suspense>
      )}
      {showTable && <ResultTable result={result} {...options} />}

      {result.truncated && (
        <Alert variant="warning" role="status" className="text-sm">
          {t("chat.truncated", { count: new Intl.NumberFormat(locale).format(result.row_count) })}
        </Alert>
      )}
    </section>
  );
}
