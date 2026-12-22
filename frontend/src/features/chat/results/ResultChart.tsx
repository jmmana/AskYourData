import { chartLibrary } from "@/features/chat/results/chartLibrary";
import type { ChartAdapter } from "./ChartAdapter";

/** Adaptador activo. Este módulo es el único punto de carga diferida de la librería de gráficos. */
export const ResultChart: ChartAdapter = chartLibrary;
