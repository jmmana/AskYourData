import type { ViewKind } from "./shape";

function vocabulary(groups: Partial<Record<ViewKind, string[]>>): Map<string, ViewKind> {
  return new Map(
    Object.entries(groups).flatMap(([view, list]) =>
      list.map((word) => [word, view as ViewKind] as const),
    ),
  );
}

/** Palabras que por sí solas piden una vista (sin tildes ni mayúsculas). */
const STRONG = vocabulary({
  table: ["tabla", "tablas", "listado", "listados", "lista", "listas", "table", "tables", "list"],
  bar: ["barras"],
  pie: ["circular"],
  line: ["evolucion", "tendencia", "tendencias", "trend", "trends"],
});

/**
 * Palabras que también son datos corrientes («línea de producto», «ventas en línea», «área»,
 * «torta» o «pastel» en una panadería, «bar» como local): solo piden una vista cerca de una palabra
 * de gráfico («gráfico de líneas», «pie chart»).
 */
const WEAK = vocabulary({
  bar: ["barra", "bar", "bars"],
  pie: ["torta", "pastel", "pie"],
  line: ["linea", "lineas", "line", "lines"],
  area: ["area", "areas"],
});

const CHART = new Set([
  ...["grafico", "graficos", "grafica", "graficas", "diagrama"],
  ...["chart", "graph", "plot"],
]);

/** Máxima distancia, en palabras, de una palabra débil a la de gráfico («gráfico de barras» = 2). */
const MAX_WEAK_DISTANCE = 3;

function words(text: string): string[] {
  return (
    text
      .normalize("NFD")
      .replace(/\p{M}/gu, "")
      .toLowerCase()
      .match(/[\p{L}\p{N}]+/gu) ?? []
  );
}

/**
 * Vista que la pregunta pide de forma explícita («Muéstrame la tabla de…», «en un gráfico
 * circular»), o `null`. Compara palabras completas, sin mayúsculas ni tildes. Si hay varias, gana
 * la más cercana a una palabra de gráfico y, a igual distancia, la primera.
 */
export function requestedView(question: string): ViewKind | null {
  const tokens = words(question);
  const charts = tokens.flatMap((word, index) => (CHART.has(word) ? [index] : []));
  const distance = (index: number) =>
    Math.min(Infinity, ...charts.map((chart) => Math.abs(chart - index)));

  let best: ViewKind | null = null;
  let bestDistance = Infinity;
  for (const [index, word] of tokens.entries()) {
    const strong = STRONG.get(word);
    const view = strong ?? WEAK.get(word);
    if (!view) continue;
    const d = distance(index);
    if (!strong && d > MAX_WEAK_DISTANCE) continue;
    if (best === null || d < bestDistance) {
      best = view;
      bestDistance = d;
    }
  }
  return best;
}
