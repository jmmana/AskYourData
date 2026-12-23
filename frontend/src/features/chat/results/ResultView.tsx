import { AreaChart as AreaIcon, BarChart3, Download, Maximize2, PieChart as PieIcon, Table2, TrendingUp } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import type { ReactNode } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useI18n, type TranslationKey } from "@/lib/i18n";
import type { ResultData, SqlData } from "../types";
import { downloadCsv } from "./csv";
import { DataGridModal } from "./DataGridModal";
import { DEFAULT_LOCALE, formatNumber } from "./format";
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
  /** Por defecto, el del modelo semántico, que llega con el resultado. */
  locale?: string;
  /** Vista que pidió la persona en la pregunta (ver `requestedView`). */
  requestedView?: ViewKind | null;
}

const VIEW_LABEL: Record<ViewKind, { key: TranslationKey; icon: ReactNode }> = {
  kpi: { key: "chat.view.kpi", icon: <TrendingUp aria-hidden className="size-4" /> },
  line: { key: "chat.view.line", icon: <TrendingUp aria-hidden className="size-4" /> },
  bar: { key: "chat.view.bar", icon: <BarChart3 aria-hidden className="size-4" /> },
  pie: { key: "chat.view.pie", icon: <PieIcon aria-hidden className="size-4" /> },
  area: { key: "chat.view.area", icon: <AreaIcon aria-hidden className="size-4" /> },
  stacked: { key: "chat.view.stacked", icon: <BarChart3 aria-hidden className="size-4" /> },
  table: { key: "chat.view.table", icon: <Table2 aria-hidden className="size-4" /> },
};

export function ResultView({
  result,
  sql,
  metricLabels = {},
  locale: chosenLocale,
  requestedView,
}: ResultViewProps) {
  const { t } = useI18n();
  const shape = detectShape(result);
  const [chosen, setChosen] = useState<ViewKind | null>(null);
  const [gridOpen, setGridOpen] = useState(false);
  const [gridTab, setGridTab] = useState<"summary" | "detail">("summary");

  // Orden: lo que elige la persona con el selector, la vista que propone el servidor, la que pidió
  // en la pregunta y, por último, la automática según la forma del resultado.
  const usable = (kind: ViewKind | null | undefined) =>
    kind && shape.available.includes(kind) ? kind : null;
  const view =
    usable(chosen) ?? usable(result.preferred_view) ?? usable(requestedView) ?? shape.auto;
  const locale = chosenLocale ?? result.locale ?? DEFAULT_LOCALE;
  const options = { locale, currency: result.currency, percent: result.format === "percent" };

  if (result.rows.length === 0) {
    return <p className="text-sm text-muted-foreground">{t("chat.noRows")}</p>;
  }

  const current = shape.comparison?.current ?? shape.measureIndexes[0] ?? 0;
  const metricName = result.columns[current];
  const hasDetail = Boolean(result.detail_rows && result.detail_rows.length > 0);
  const detailCount = result.detail_row_count ?? result.detail_rows?.length ?? result.rows.length;

  const openModal = (initial: "summary" | "detail") => {
    setGridTab(initial);
    setGridOpen(true);
  };

  return (
    <section aria-label={t("chat.resultAria")} className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2">
        {shape.available.length > 1 && (
          <div role="group" aria-label={t("chat.resultViewAria")} className="flex flex-wrap gap-1">
            {shape.available.map((kind) => (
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
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          {(view === "table" || hasDetail) && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => openModal(view === "kpi" && hasDetail ? "detail" : "summary")}
            >
              <Maximize2 aria-hidden className="size-3.5" />
              {t("chat.gridOpen")}
            </Button>
          )}
          <Button size="sm" variant="outline" onClick={() => downloadCsv(result)}>
            <Download aria-hidden className="size-4" />
            {t("chat.exportCsv")}
          </Button>
        </div>
      </div>

      {shape.constants.length > 0 && (
        <p className="text-sm text-muted-foreground">
          {shape.constants.map((c) => `${result.columns[c.index]}: ${c.value}`).join(" · ")}
        </p>
      )}

      {view === "kpi" && (
        <div className="flex flex-col gap-2">
          <div
            onClick={hasDetail ? () => openModal("detail") : undefined}
            className={hasDetail ? "cursor-pointer transition-opacity hover:opacity-95" : undefined}
          >
            <KpiCard
              label={(sql?.metric && metricLabels[sql.metric]) || metricLabels[metricName] || metricName}
              period={sql?.period?.label}
              value={result.rows[0][current]}
              previous={shape.comparison ? result.rows[0][shape.comparison.previous] : undefined}
              {...options}
            />
          </div>
          {hasDetail && (
            <Button
              type="button"
              size="sm"
              variant="outline"
              className="self-start"
              onClick={() => openModal("detail")}
            >
              <Table2 aria-hidden className="size-4" />
              {t("chat.gridKpiButton", {
                count: formatNumber(detailCount, { locale }),
              })}
            </Button>
          )}
        </div>
      )}
      {(view === "line" || view === "bar" || view === "pie" || view === "area" || view === "stacked") && (
        <Suspense
          fallback={<div role="status" aria-label={t("chat.loadingChart")} className="h-72" />}
        >
          <ResultChart result={result} shape={shape} kind={view} {...options} />
        </Suspense>
      )}
      {view === "table" && (
        <ResultTable
          result={result}
          locale={locale}
          onOpenGrid={() => openModal("summary")}
          rowHint={t("chat.gridRowHint")}
        />
      )}

      {result.truncated && (
        <Alert variant="warning" role="status" className="text-sm">
          {t("chat.truncated", { count: formatNumber(result.row_count, { locale }) })}
        </Alert>
      )}

      {gridOpen && (
        <DataGridModal
          open={gridOpen}
          onOpenChange={setGridOpen}
          result={result}
          locale={locale}
          initialTab={gridTab}
        />
      )}
    </section>
  );
}
