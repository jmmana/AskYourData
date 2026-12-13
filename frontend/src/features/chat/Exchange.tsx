import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/lib/i18n";
import { AnalysisCard } from "./AnalysisCard";
import { Clarification } from "./Clarification";
import { Reasoning } from "./Reasoning";
import { ResultView } from "./results/ResultView";
import { SqlBlock } from "./SqlBlock";
import type { TurnState } from "./turnReducer";

export interface ResultFormat {
  locale?: string;
  currency?: string;
  metricLabels: Record<string, string>;
}

interface ExchangeProps {
  question: string;
  turn: TurnState;
  onOption?: (option: string) => void;
  onRetry?: () => void;
  format: ResultFormat;
  live?: boolean;
  /** El chat embebido puede ocultar el detalle técnico (sigue en la auditoría). */
  showSql?: boolean;
  showReasoning?: boolean;
  thinkingLabel?: string;
}

/** Una pregunta con todo lo que el turno fue emitiendo: razonamiento, texto, resultado (tabla y gráfico a la vez) y, al final, el SQL. */
export function Exchange({
  question,
  turn,
  onOption,
  onRetry,
  format,
  live = false,
  showSql = true,
  showReasoning = true,
  thinkingLabel,
}: ExchangeProps) {
  const { t } = useI18n();
  const text = turn.answer || turn.clarification?.question || "";
  return (
    <article className="flex flex-col gap-3">
      <p className="self-end rounded-xl bg-accent px-3 py-2 text-accent-foreground">{question}</p>
      {showReasoning && (
        <Reasoning
          steps={turn.steps}
          reasoning={turn.reasoning}
          streaming={turn.status === "streaming"}
        />
      )}
      {turn.status === "streaming" && !text && turn.steps.length === 0 && (
        <Alert variant="info" className="text-sm">
          {thinkingLabel ?? t("chat.thinking")}
        </Alert>
      )}
      {text && <p className="whitespace-pre-wrap">{text}</p>}
      {turn.result && <ResultView result={turn.result} sql={turn.sql} {...format} />}
      <AnalysisCard turn={turn} />
      {live && turn.status === "clarifying" && turn.clarification && (
        <Clarification
          question={turn.clarification.question}
          options={turn.clarification.options}
          onSelect={(option) => onOption?.(option)}
        />
      )}
      {showSql && turn.sql && <SqlBlock sql={turn.sql} streaming={turn.status === "streaming"} />}
      {turn.status === "error" && turn.error && (
        <div className="flex flex-wrap items-center gap-3">
          <Alert variant="error" className="text-sm">
            {turn.error.message}
          </Alert>
          {live && turn.error.recoverable && onRetry && (
            <Button variant="outline" size="sm" onClick={onRetry}>
              {t("chat.retry")}
            </Button>
          )}
        </div>
      )}
    </article>
  );
}
