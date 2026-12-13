import type { Locale } from "@/lib/i18n";
import type { MetricInfo } from "./api";

const FALLBACK: Record<Locale, string[]> = {
  es: ["¿Qué puedo preguntar sobre mis datos?"],
  en: ["What can I ask about my data?"],
};

/** Preguntas de ejemplo a partir de las métricas del catálogo (máximo `limit`). */
export function buildSuggestions(
  metrics: MetricInfo[],
  limit = 4,
  locale: Locale = "es",
): string[] {
  if (metrics.length === 0) return FALLBACK[locale];
  return metrics.slice(0, limit).map((metric) => {
    const label = metric.label.trim().toLocaleLowerCase(locale);
    if (locale === "en") {
      return metric.requires_period === false
        ? `Show me ${label}`
        : `Show me ${label} for this month`;
    }
    return metric.requires_period === false
      ? `Muéstrame ${label}`
      : `Muéstrame ${label} de este mes`;
  });
}
