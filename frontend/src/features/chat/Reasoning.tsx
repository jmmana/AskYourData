import { AlertTriangle, Check, ChevronRight, Loader2, XCircle } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";
import { useI18n, type TranslateFn } from "@/lib/i18n";
import type { StepData, StepStatus } from "./types";

interface ReasoningProps {
  steps: StepData[];
  reasoning: string | null;
  /** El turno sigue en curso: se anima el paso activo. */
  streaming: boolean;
}

const STATUS_KEY: Record<StepStatus, "chat.status.running" | "chat.status.done" | "chat.status.warning" | "chat.status.error"> = {
  running: "chat.status.running",
  done: "chat.status.done",
  warning: "chat.status.warning",
  error: "chat.status.error",
};

const NODE: Record<StepStatus, string> = {
  running:
    "border-indigo-500 bg-indigo-50 text-indigo-600 dark:bg-indigo-950/60 dark:text-indigo-300",
  done: "border-emerald-500 bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300",
  warning: "border-amber-500 bg-amber-50 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300",
  error: "border-destructive bg-destructive/10 text-destructive",
};

/** Tramo vertical que une un paso con el siguiente, del color del paso que deja atrás. */
const CONNECTOR: Record<StepStatus, string> = {
  running: "bg-indigo-300 dark:bg-indigo-800",
  done: "bg-emerald-400/70 dark:bg-emerald-700",
  warning: "bg-amber-400/70 dark:bg-amber-700",
  error: "bg-destructive/50",
};

function StepIcon({ status }: { status: StepStatus }): ReactNode {
  // `motion-reduce:animate-none` respeta prefers-reduced-motion.
  const base = "size-3.5 shrink-0";
  switch (status) {
    case "running":
      return <Loader2 aria-hidden className={`${base} animate-spin motion-reduce:animate-none`} />;
    case "done":
      return <Check aria-hidden className={base} />;
    case "warning":
      return <AlertTriangle aria-hidden className={base} />;
    case "error":
      return <XCircle aria-hidden className={base} />;
  }
}

/** Resumen de una línea para la cabecera. */
function summarizeSteps(steps: StepData[], t: TranslateFn): string {
  const count = steps.length;
  const parts = [count === 1 ? t("chat.stepOne") : t("chat.stepMany", { count })];
  const warnings = steps.filter((s) => s.status === "warning").length;
  const errors = steps.filter((s) => s.status === "error").length;
  if (warnings) {
    parts.push(warnings === 1 ? t("chat.warningOne") : t("chat.warningMany", { count: warnings }));
  }
  if (errors) {
    parts.push(errors === 1 ? t("chat.errorOne") : t("chat.errorMany", { count: errors }));
  }
  return parts.join(" · ");
}

/**
 * El paso a paso de cómo se llegó a la respuesta, en vertical y visible siempre: durante el turno
 * y también al terminar. La cabecera permite plegarlo si la persona lo decide.
 */
export function Reasoning({ steps, reasoning, streaming }: ReasoningProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(true);
  if (steps.length === 0 && !reasoning) return null;
  const summary = summarizeSteps(steps, t);

  return (
    <section aria-label={t("chat.reasoningAria")} className="rounded-xl border bg-card text-sm shadow-2xs">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="flex w-full items-center gap-2 rounded-xl px-4 py-2.5 text-left text-muted-foreground transition-colors hover:text-foreground"
      >
        <ChevronRight
          aria-hidden
          className={`size-4 shrink-0 transition-transform duration-200 motion-reduce:transition-none ${open ? "rotate-90" : ""}`}
        />
        <span className="font-medium">
          {streaming ? t("chat.reasoningLive") : t("chat.reasoningSummary", { summary })}
        </span>
        {streaming && (
          <span
            aria-hidden
            className="ml-auto inline-flex size-2 rounded-full bg-indigo-500 animate-ping motion-reduce:animate-none"
          />
        )}
      </button>
      <div aria-live="polite" className={open ? "border-t px-4 py-3" : "px-4"}>
        {open && (
          <>
            {steps.length > 0 && (
              <ol aria-label={t("chat.reasoningAria")} className="flex flex-col">
                {steps.map((step, idx) => {
                  const hasNext = idx < steps.length - 1;
                  return (
                    <li key={step.id} className="relative flex gap-3 pb-3 last:pb-0">
                      {hasNext && (
                        <span
                          aria-hidden
                          className={`absolute top-7 bottom-0 left-3 w-0.5 -translate-x-1/2 rounded-full ${CONNECTOR[step.status]}`}
                        />
                      )}
                      <span className="relative flex size-6 shrink-0 items-center justify-center">
                        {step.status === "running" && (
                          <span
                            aria-hidden
                            className="absolute inset-0 rounded-full bg-indigo-400/40 animate-ping motion-reduce:animate-none"
                          />
                        )}
                        <span
                          className={`relative flex size-6 items-center justify-center rounded-full border-2 transition-colors duration-300 ${NODE[step.status]}`}
                        >
                          <StepIcon status={step.status} />
                        </span>
                      </span>
                      <div className="min-w-0 pt-0.5">
                        <p className="leading-snug font-medium text-foreground">
                          {step.label}
                          <span className="sr-only"> ({t(STATUS_KEY[step.status])})</span>
                        </p>
                        {step.detail && (
                          <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{step.detail}</p>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}
            {reasoning && (
              <p
                className={`${steps.length > 0 ? "mt-3" : ""} rounded-md border-l-2 border-indigo-500/60 bg-muted/40 px-3 py-2 text-xs leading-relaxed whitespace-pre-wrap text-muted-foreground`}
              >
                {reasoning}
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}
