// `askyourdata.js`: cargador mínimo que se incluye con un <script defer> clásico. Trae el widget
// (un módulo ES con partes que se descargan solo si hacen falta: gráficos y formato de SQL) desde
// la misma carpeta, es decir, desde la instancia de AskYourData y no desde la página anfitriona.
const FILE = "askyourdata-widget.js";

const current = document.currentScript;
const own =
  current instanceof HTMLScriptElement && current.src
    ? current.src
    : (document.querySelector<HTMLScriptElement>('script[src*="askyourdata.js"]')?.src ?? "");

if (own) {
  import(/* @vite-ignore */ new URL(FILE, own).href).catch((error: unknown) => {
    console.error("AskYourData: no se pudo cargar el widget", error);
  });
} else {
  console.error("AskYourData: no se encontró la URL de askyourdata.js");
}
