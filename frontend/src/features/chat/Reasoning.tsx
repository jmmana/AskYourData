import { AlertTriangle, Check, ChevronRight, Loader2, XCircle } from "lucide-react";
import { useState } from "react";
import type { ReactNode } from "react";
import { useI18n, type TranslateFn } from "@/lib/i18n";
import type { StepData, StepStatus } from "./types";

interface ReasoningProps {
  steps: StepData[];
  reasoning: string | null;
  /** El turno sigue en curso: el bloque se mantiene abierto. */
  streaming: boolean;
}

const STATUS_KEY: Record<StepStatus, "chat.status.running" | "chat.status.done" | "chat.status.warning" | "chat.status.error"> = {
  running: "chat.status.running",
  done: "chat.status.done",
  warning: "chat.status.warning",
  error: "chat.status.error",
};

const NODE_RING: Record<StepStatus, string> = {
  running:
    "border-indigo-500 bg-indigo-50 text-indigo-600 shadow-xs dark:bg-indigo-950/60 dark:text-indigo-300",
  done:
    "border-emerald-500 bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300",
  warning:
    "border-amber-500 bg-amber-50 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300",
  error:
    "border-destructive bg-destructive/10 text-destructive",
};

const CONNECTOR_FILL: Record<StepStatus, string> = {
  running: "w-2/3 animate-pulse bg-indigo-500 motion-reduce:animate-none",
  done: "w-full bg-emerald-500",
  warning: "w-full bg-amber-500",
  error: "w-full bg-destructive",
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

/** Resumen de una línea para el bloque plegado. */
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

export function Reasoning({ steps, reasoning, streaming }: ReasoningProps) {
  const { t } = useI18n();
  // `null` = sin decisión de la persona: abierto mientras dura el turno, plegado al final.
  const [manual, setManual] = useState<boolean | null>(null);
  if (steps.length === 0 && !reasoning) return null;
  const open = manual ?? streaming;
  const summary = summarizeSteps(steps, t);

  return (
    <section aria-label={t("chat.reasoningAria")} className="rounded-xl border bg-card text-sm shadow-2xs">
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setManual(!open)}
        className="flex w-full items-center gap-2 px-3 py-2 text-left text-muted-foreground transition-colors hover:text-foreground"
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
      <div aria-live="polite" className={open ? "border-t px-3 pb-3 pt-3" : "px-3"}>
        {open && (
          <>
            {steps.length > 0 && (
              <ol
                aria-label={t("chat.reasoningAria")}
                className="flex flex-col gap-3 sm:flex-row sm:items-start sm:gap-0"
              >
                {steps.map((step, idx) => {
                  const hasNext = idx < steps.length - 1;
                  return (
                    <li
                      key={step.id}
                      className="flex flex-1 items-start gap-2.5 transition-all duration-300 sm:flex-col sm:gap-0"
                    >
                      <div className="flex items-center sm:w-full">
                        <div className="relative flex items-center justify-center">
                          {step.status === "running" && (
                            <span
                              aria-hidden
                              className="absolute inset-0 rounded-full bg-indigo-400/40 animate-ping motion-reduce:animate-none"
                            />
                          )}
                          <span
                            className={`relative z-10 flex size-7 shrink-0 items-center justify-center rounded-full border-2 transition-all duration-300 ${NODE_RING[step.status]}`}
                          >
                            <StepIcon status={step.status} />
                          </span>
                        </div>

                        {hasNext && (
                          <div
                            aria-hidden
                            className="hidden h-0.5 flex-1 overflow-hidden rounded-full bg-border sm:mx-2 sm:block"
                          >
                            <div
                              className={`h-full rounded-full transition-all duration-500 ease-out motion-reduce:transition-none ${CONNECTOR_FILL[step.status]}`}
                            />
                          </div>
                        )}
                      </div>

                      <div className="min-w-0 sm:mt-2 sm:pr-3">
                        <span className="block text-xs font-medium leading-snug text-foreground">
                          {step.label}
                          <span className="sr-only"> ({t(STATUS_KEY[step.status])})</span>
                        </span>
                        {step.detail && (
                          <span className="mt-0.5 block text-[11px] leading-snug text-muted-foreground">
                            — {step.detail}
                          </span>
                        )}
                        {step.status === "running" && (
                          <span
                            aria-hidden
                            className="mt-1.5 block h-1 w-14 overflow-hidden rounded-full bg-indigo-100 dark:bg-indigo-950"
                          >
                            <span className="block h-full w-2/3 animate-pulse rounded-full bg-indigo-500 motion-reduce:animate-none" />
                          </span>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ol>
            )}
            {reasoning && (
              <p className="mt-3 whitespace-pre-wrap rounded-md border-l-2 border-indigo-500/60 bg-muted/35 px-3 py-2 text-xs text-muted-foreground">
                {reasoning}
              </p>
            )}
          </>
        )}
      </div>
    </section>
  );
}
