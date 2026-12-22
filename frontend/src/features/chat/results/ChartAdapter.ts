import type { ComponentType } from "react";
import type { ResultData } from "../types";
import type { FormatOptions } from "./format";
import type { ResultShape } from "./shape";

/** Tipos de gráfico que un adaptador debe saber dibujar. */
export type ChartKind = "line" | "bar" | "pie" | "area" | "stacked";

export interface ChartAdapterProps extends FormatOptions {
  result: ResultData;
  shape: ResultShape;
  kind: ChartKind;
}

/**
 * Contrato de la capa de gráficos: cada librería (WarUI en la app, recharts en el embed) se conecta
 * implementando este componente. No debe importar nada de `shape.ts` salvo tipos y `toNumber`.
 */
export type ChartAdapter = ComponentType<ChartAdapterProps>;
