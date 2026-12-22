import { useQuery } from "@tanstack/react-query";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { useAuth } from "@/features/auth/AuthProvider";
import { getMetrics, getSemanticChatContext, type SavedQuestion } from "@/features/chat/api";
import { requestedView } from "@/features/chat/results/requestedView";
import { ResultView } from "@/features/chat/results/ResultView";
import { useI18n } from "@/lib/i18n";
import { runPanel } from "./api";

export const PANEL_KEY = "dashboard-panel";
/** Al volver al tablero no se repiten las consultas recientes; «Actualizar» sí las repite. */
const FRESH_MS = 5 * 60 * 1000;

/** Un panel: la pregunta guardada con los datos de ahora. Un fallo no afecta a los demás. */
export function Panel({ question }: { question: SavedQuestion }) {
  const { t, locale } = useI18n();
  const { user } = useAuth();
  const source = question.datasource_id;
  const panel = useQuery({
    queryKey: [PANEL_KEY, question.id],
    queryFn: () => runPanel(question),
    staleTime: FRESH_MS,
    retry: false,
    refetchOnWindowFocus: false,
    refetchOnReconnect: false,
  });
  const metrics = useQuery({
    queryKey: ["chat-metrics", source],
    queryFn: () => getMetrics(source),
  });
  const semantic = useQuery({
    queryKey: ["chat-semantic", source],
    queryFn: () => getSemanticChatContext(source),
    enabled: user?.is_admin ?? false,
  });
  const { result, sql, answer } = panel.data ?? {};
  const time = new Date(panel.dataUpdatedAt).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
  });

  return (
    <Card role="region" aria-label={question.name} className="flex min-w-0 flex-col gap-3 p-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h2 className="min-w-0 break-words font-semibold">{question.name}</h2>
        {panel.data && (
          <p className="text-xs text-muted-foreground">
            {sql?.period?.label && `${sql.period.label} · `}
            {t("dashboards.updatedAt", { time })}
          </p>
        )}
      </div>
      {panel.isPending && (
        <div
          role="status"
          aria-label={t("dashboards.loadingPanel", { name: question.name })}
          className="h-32 animate-pulse rounded-md bg-muted motion-reduce:animate-none"
        />
      )}
      {panel.isError && (
        <Alert variant="error" className="flex flex-wrap items-center gap-2 text-sm">
          <span className="min-w-0 flex-1">{panel.error.message}</span>
          <Button size="sm" variant="outline" onClick={() => void panel.refetch()}>
            {t("chat.retry")}
          </Button>
        </Alert>
      )}
      {result ? (
        <ResultView
          result={result}
          sql={sql}
          requestedView={requestedView(question.name)}
          locale={semantic.data?.format.locale}
          currency={semantic.data?.format.currency}
          metricLabels={Object.fromEntries((metrics.data ?? []).map((m) => [m.name, m.label]))}
        />
      ) : (
        answer && <p className="text-sm">{answer}</p>
      )}
    </Card>
  );
}
