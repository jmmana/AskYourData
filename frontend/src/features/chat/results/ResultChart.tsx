import { RechartsChart } from "./RechartsChart";
import type { ChartAdapter } from "./ChartAdapter";

/** Adaptador activo. Este módulo es el único punto de carga diferida de la librería de gráficos. */
export const ResultChart: ChartAdapter = RechartsChart;
