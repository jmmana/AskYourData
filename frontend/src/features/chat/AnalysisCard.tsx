import { Loader2 } from "lucide-react";
import { Alert } from "@/components/ui/alert";
import { useI18n } from "@/lib/i18n";
import type { TurnState } from "./turnReducer";

/**
 * Análisis del resultado (ADR 0010). Va después de la respuesta y el resultado.
 * El texto en vivo no se anuncia (sin aria-live): el lector de pantalla recibe solo
 * el estado de carga y, al final, el texto definitivo.
 */
export function AnalysisCard({ turn }: { turn: TurnState }) {
  const { t } = useI18n();
  const streaming = turn.status === "streaming";
  const hasText = turn.analysis.length > 0;
  // Sin eventos de análisis (conversaciones antiguas, análisis apagado, nivel schema, fallo
  // previo) no hay tarjeta: no se puede saber de antemano si el backend lo emitirá.
  if (!hasText && !turn.analysisFinal) return null;
  const loading = streaming && !turn.analysisFinal;
  const failed = turn.status === "error" && !turn.analysisFinal;

  return (
    <section
      aria-label={t("chat.analysisTitle")}
      aria-busy={loading}
      className="flex flex-col gap-2 rounded-lg border bg-card p-3 text-sm"
    >
      <h3 className="font-medium">{t("chat.analysisTitle")}</h3>
      {hasText && <p className="whitespace-pre-wrap">{turn.analysis}</p>}
      {loading && (
        <p role="status" className="flex items-center gap-2 text-muted-foreground">
          <Loader2 aria-hidden className="size-4 animate-spin motion-reduce:animate-none" />
          {t("chat.analysisLoading")}
        </p>
      )}
      {failed && (
        <Alert variant="warning" className="text-sm">
          {t("chat.analysisError")}
        </Alert>
      )}
      {turn.analysisFinal && turn.analysisSource && (
        <p className="text-xs text-muted-foreground">
          {turn.analysisSource === "llm" ? t("chat.analysisLlm") : t("chat.analysisTemplate")}
        </p>
      )}
    </section>
  );
}
