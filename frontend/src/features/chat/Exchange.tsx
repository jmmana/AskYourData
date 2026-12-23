import { ShieldAlert } from "lucide-react";
import type { ComponentType, ReactNode } from "react";
import { Alert } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { useI18n } from "@/lib/i18n";
import { AnalysisCard } from "./AnalysisCard";
import { Clarification } from "./Clarification";
import { Markdown } from "./Markdown";
import { Reasoning } from "./Reasoning";
import { requestedView as viewFromQuestion } from "./results/requestedView";
import { ResultView } from "./results/ResultView";
import type { ViewKind } from "./results/shape";
import { SqlDialog, type DiagramTabsProps } from "./SqlDialog";
import type { TurnState } from "./turnReducer";

export interface ResultFormat {
  locale?: string;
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
  /** Pestañas del diagrama: con ellas sale «Diagrama» junto a «SQL» (la app; el widget no). */
  diagramTabs?: ComponentType<DiagramTabsProps>;
  showReasoning?: boolean;
  thinkingLabel?: string;
  /**
   * Vista que pidió la persona, ya resuelta con las aclaraciones previas (`requestedViews`). Sin
   * ella se usa la que pida la propia pregunta.
   */
  requestedView?: ViewKind | null;
  /** Lo que va al pie de la respuesta (la app pone la valoración; el widget, nada). */
  footer?: ReactNode;
}

/** Una pregunta con todo lo que el turno fue emitiendo: razonamiento, texto, resultado (una vista a la vez, con selector) y, al final, el SQL. */
export function Exchange({
  question,
  turn,
  onOption,
  onRetry,
  format,
  live = false,
  showSql = true,
  diagramTabs,
  showReasoning = true,
  thinkingLabel,
  requestedView,
  footer,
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
      {text && turn.refused ? (
        <Alert
          as="div"
          role="status"
          className="flex gap-3 rounded-xl border border-amber-500/60 bg-amber-50 p-3 dark:bg-amber-950/40"
        >
          <ShieldAlert
            className="mt-0.5 size-5 shrink-0 text-amber-700 dark:text-amber-300"
            aria-hidden
          />
          <div className="min-w-0">
            <p className="font-semibold text-amber-800 dark:text-amber-200">{t("chat.refused")}</p>
            <Markdown text={text} />
          </div>
        </Alert>
      ) : (
        text && <Markdown text={text} />
      )}
      {turn.result && (
        <ResultView
          result={turn.result}
          sql={turn.sql}
          requestedView={requestedView === undefined ? viewFromQuestion(question) : requestedView}
          {...format}
        />
      )}
      <AnalysisCard turn={turn} />
      {live && turn.status === "clarifying" && turn.clarification && (
        <Clarification
          question={turn.clarification.question}
          options={turn.clarification.options}
          onSelect={(option) => onOption?.(option)}
        />
      )}
      {showSql && turn.sql && <SqlDialog sql={turn.sql} DiagramTabs={diagramTabs} />}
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
      {footer}
    </article>
  );
}
