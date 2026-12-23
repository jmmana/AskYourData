import type { ChartAdapterProps, ChartKind } from "./ChartAdapter";
import { formatNumber } from "./format";
import { toNumber } from "./shape";

export const CHART_COLORS = ["#2563eb", "#d97706", "#059669", "#7c3aed", "#db2777", "#0891b2"];

const KIND_NAME: Record<ChartKind, string> = {
  line: "líneas",
  bar: "barras",
  pie: "torta",
  area: "área",
  stacked: "barras apiladas",
};

export type ChartPoint = Record<string, string | number | null> & { label: string };

export interface ChartMeasure {
  /** Campo del punto; no es el nombre de la columna, que podría repetirse o llamarse `label`. */
  key: string;
  name: string;
  color: string;
}

export interface ChartData {
  points: ChartPoint[];
  measures: ChartMeasure[];
  /** Nombre accesible del gráfico. */
  title: string;
  format: (value: unknown) => string;
}

/** Puntos, medidas y textos de un gráfico, iguales para cualquier librería que lo dibuje. */
export function buildChartData({ result, shape, kind, locale, currency, percent }: ChartAdapterProps): ChartData {
  const measures = shape.measureIndexes.map((index, n) => ({
    key: `m${n}`,
    name: result.columns[index],
    color: CHART_COLORS[n % CHART_COLORS.length],
  }));
  const points = result.rows.map((row) => {
    const label = row[shape.labelIndex];
    const point: ChartPoint = {
      label: label === null || label === undefined ? "—" : String(label),
    };
    shape.measureIndexes.forEach((index, n) => {
      point[`m${n}`] = toNumber(row[index]);
    });
    return point;
  });
  // Con categorías, de mayor a menor por la primera medida (los nulos al final).
  if (!shape.timeAxis) {
    points.sort((a, b) => {
      const x = a.m0;
      const y = b.m0;
      if (typeof x !== "number") return typeof y === "number" ? 1 : 0;
      if (typeof y !== "number") return -1;
      return y - x;
    });
  }
  // El eje X no repite etiquetas: las repetidas llevan un sufijo (2), (3)…
  const seen = new Map<string, number>();
  for (const point of points) {
    const n = (seen.get(point.label) ?? 0) + 1;
    seen.set(point.label, n);
    if (n > 1) point.label = `${point.label} (${n})`;
  }
  // La torta solo dibuja la primera medida.
  const drawn = kind === "pie" ? measures.slice(0, 1) : measures;
  return {
    points,
    measures: drawn,
    title: `Gráfico de ${KIND_NAME[kind]} de ${drawn.map((m) => m.name).join(", ")} por ${result.columns[shape.labelIndex]}`,
    format: (value) => {
      const n = toNumber(value);
      return n === null ? "" : formatNumber(n, { locale, currency, percent });
    },
  };
}

/** Porciones de una torta: solo valores positivos. */
export function pieSlices({ points }: ChartData): { name: string; value: number }[] {
  return points.flatMap((point) =>
    typeof point.m0 === "number" && point.m0 > 0 ? [{ name: point.label, value: point.m0 }] : [],
  );
}

const MAX_LABEL_CHARS = 14;

/** Etiqueta del eje X recortada; el nombre completo queda en el título o la ventana emergente. */
export function truncateLabel(text: string): string {
  return text.length > MAX_LABEL_CHARS ? `${text.slice(0, MAX_LABEL_CHARS - 1)}…` : text;
}
