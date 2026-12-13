import type { ResultData } from "../types";
import { cellText, neutralizeFormula } from "./csv";

/** Celda para `write-excel-file`: texto (`@`, nunca fórmula), número o vacío. */
export type XlsxCell = { type: StringConstructor; value: string; format: "@" } | { type: NumberConstructor; value: number } | null;

function toCell(value: unknown): XlsxCell {
  if (value === null || value === undefined) return null;
  if (typeof value === "number" && Number.isFinite(value)) return { type: Number, value };
  // Todo lo demás va como texto: una cadena que empiece por = + - @ se neutraliza además
  // de declararse texto, para que ninguna hoja la trate como fórmula.
  return { type: String, value: neutralizeFormula(cellText(value)), format: "@" };
}

/** Filas del XLSX: la cabecera (también neutralizada) y los valores crudos. */
export function toXlsxRows(result: Pick<ResultData, "columns" | "rows">): XlsxCell[][] {
  const header = result.columns.map((name) => toCell(String(name)));
  return [header, ...result.rows.map((row) => row.map(toCell))];
}

/**
 * Descarga el resultado como XLSX. La librería se importa aquí, a demanda, para que quede en
 * un chunk aparte y no pese en la carga inicial. El archivo se arma en el navegador: el
 * servidor no guarda filas ni genera XLSX.
 */
export async function downloadXlsx(result: ResultData, filename = "resultado.xlsx"): Promise<void> {
  const { default: writeXlsxFile } = await import("write-excel-file/browser");
  const blob = await writeXlsxFile(toXlsxRows(result) as never, { sheet: "Resultado" }).toBlob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
