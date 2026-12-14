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

export type QuestionBankCategory = "tables" | "charts" | "kpis" | "interactive";

export interface QuestionBankItem {
  id: string;
  category: QuestionBankCategory;
  categoryLabel: string;
  title: string;
  prompt: string;
  description: string;
}

/**
 * Id (en `GET /demos`) de la demo para la que está escrito el banco de preguntas. Sus preguntas
 * nombran tablas de esa base («ventas», «facturas», sucursales…): con cualquier otra fuente,
 * propia de la empresa u otra demo, el banco no se ofrece.
 */
export const QUESTION_BANK_DEMO_ID = "ventas";

export function buildQuestionBank(locale: Locale = "es"): QuestionBankItem[] {
  if (locale === "en") {
    return [
      {
        id: "tbl-branch-channel",
        category: "tables",
        categoryLabel: "Tables",
        title: "Sales table by branch & channel",
        prompt: "Muéstrame la tabla de ventas por sucursal y canal",
        description: "Summary table with click-to-open full grid modal",
      },
      {
        id: "tbl-invoices",
        category: "tables",
        categoryLabel: "Tables",
        title: "Recent invoices detail",
        prompt: "Listado de facturas recientes con detalle",
        description: "Individual invoice rows ready to search and sort",
      },
      {
        id: "chart-ask-type",
        category: "charts",
        categoryLabel: "Charts",
        title: "Plot sales (interactive choice)",
        prompt: "Muéstrame gráficamente las ventas",
        description: "Asks which chart type you prefer before plotting",
      },
      {
        id: "chart-monthly-line",
        category: "charts",
        categoryLabel: "Charts",
        title: "Monthly revenue trend (line)",
        prompt: "Evolución mensual de ventas en gráfico de líneas",
        description: "Monthly time series across the dataset",
      },
      {
        id: "chart-pie-cat",
        category: "charts",
        categoryLabel: "Charts",
        title: "Sales by category (pie)",
        prompt: "Ventas por categoría en gráfico circular",
        description: "Category breakdown rendered as a donut chart",
      },
      {
        id: "kpi-month",
        category: "kpis",
        categoryLabel: "KPIs",
        title: "Net sales this month",
        prompt: "¿Cuánto vendí este mes?",
        description: "Headline KPI plus button to inspect underlying rows",
      },
      {
        id: "kpi-top-products",
        category: "kpis",
        categoryLabel: "KPIs",
        title: "Top 10 best-selling products",
        prompt: "Top 10 productos más vendidos",
        description: "Product ranking by units sold",
      },
      {
        id: "demo-clarify-branch",
        category: "interactive",
        categoryLabel: "Clarification",
        title: "Bogotá branch disambiguation",
        prompt: "¿Cuánto vendió la tienda de Bogotá este mes?",
        description: "Prompts to pick between the 3 Bogotá stores",
      },
    ];
  }

  return [
    {
      id: "tbl-branch-channel",
      category: "tables",
      categoryLabel: "Tablas",
      title: "Tabla de ventas por sucursal y canal",
      prompt: "Muéstrame la tabla de ventas por sucursal y canal",
      description: "Tabla interactiva; haz clic en una fila para abrir la grilla completa",
    },
    {
      id: "tbl-invoices",
      category: "tables",
      categoryLabel: "Tablas",
      title: "Listado de facturas recientes",
      prompt: "Listado de facturas recientes con detalle",
      description: "Registros individuales para buscar, ordenar y exportar",
    },
    {
      id: "chart-ask-type",
      category: "charts",
      categoryLabel: "Gráficos",
      title: "Ventas gráficamente (elige el gráfico)",
      prompt: "Muéstrame gráficamente las ventas",
      description: "La IA pregunta qué tipo de gráfico prefieres antes de dibujarlo",
    },
    {
      id: "chart-monthly-line",
      category: "charts",
      categoryLabel: "Gráficos",
      title: "Evolución mensual en líneas",
      prompt: "Evolución mensual de ventas en gráfico de líneas",
      description: "Serie temporal mes a mes de los ingresos",
    },
    {
      id: "chart-pie-cat",
      category: "charts",
      categoryLabel: "Gráficos",
      title: "Ventas por categoría en gráfico circular",
      prompt: "Ventas por categoría en gráfico circular",
      description: "Distribución por categoría en gráfico de torta",
    },
    {
      id: "kpi-month",
      category: "kpis",
      categoryLabel: "KPIs",
      title: "¿Cuánto vendí este mes?",
      prompt: "¿Cuánto vendí este mes?",
      description: "Indicador total + acceso a la tabla de facturas del mes",
    },
    {
      id: "kpi-top-products",
      category: "kpis",
      categoryLabel: "KPIs",
      title: "Top 10 productos más vendidos",
      prompt: "Top 10 productos más vendidos",
      description: "Ranking por unidades vendidas con cambio rápido a tabla",
    },
    {
      id: "demo-clarify-branch",
      category: "interactive",
      categoryLabel: "Aclaración",
      title: "¿Cuánto vendió la tienda de Bogotá?",
      prompt: "¿Cuánto vendió la tienda de Bogotá este mes?",
      description: "Pide elegir entre las 3 sucursales de Bogotá",
    },
    {
      id: "demo-guard-pii",
      category: "interactive",
      categoryLabel: "Seguridad",
      title: "Probar guardián SQL (datos sensibles)",
      prompt: "Dame el correo y documento de los clientes",
      description: "Demuestra cómo se bloquean columnas personales ocultas",
    },
  ];
}
