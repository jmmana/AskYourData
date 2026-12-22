import { waitFor } from "@testing-library/react";
// Carga WarUI antes de las pruebas: la primera importación es lenta y agotaría su tiempo.
import "@/features/chat/results/WarUiChart";

export const CHARTS = "war-bar-chart, war-line-chart, war-pie-chart";

/**
 * Gráfico de WarUI cuyo nombre accesible coincide. El nombre vive en el Shadow DOM, que las
 * consultas de testing-library no atraviesan (WarUI#3570).
 */
export function findChart(name: RegExp): Promise<Element> {
  return waitFor(
    () => {
      for (const chart of document.querySelectorAll(CHARTS)) {
        const named = chart.shadowRoot?.querySelectorAll("[aria-label], svg > title") ?? [];
        for (const node of named) {
          if (name.test(node.getAttribute("aria-label") ?? node.textContent ?? "")) return chart;
        }
      }
      throw new Error(`No hay ningún gráfico con el nombre ${name}`);
    },
    { timeout: 4000 },
  );
}
