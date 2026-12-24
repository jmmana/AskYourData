import type { DiagramPoint } from "@warlockcode/warui-core";
import { CARD_INSET } from "./cardSize";
import type { EdgeLabelData } from "./types";

const HANDLE = 16;

/** Etiqueta de una conexión, sobre la línea: qué columnas une y de qué tablas son. */
export function EdgeLabel({ label, onSelect }: { label: EdgeLabelData; onSelect: () => void }) {
  const { text, sourceColor, targetColor, isSelected, isRelated, dimmed } = label;
  return (
    <button
      type="button"
      onClick={onSelect}
      style={{ borderColor: isSelected || isRelated ? targetColor : undefined }}
      // Ya elegida deja pasar el ratón, para arrastrar la línea que tiene debajo.
      className={`inline-flex cursor-pointer items-center gap-1.5 whitespace-nowrap rounded-md border border-border bg-card/95 px-2 py-0.5 font-mono text-[10px] font-semibold text-foreground shadow-xs ${
        isSelected ? "ring-2 ring-indigo-500/70" : "pointer-events-auto"
      } ${dimmed ? "opacity-30" : ""}`}
    >
      <span className="size-2 rounded-full" style={{ backgroundColor: sourceColor }} aria-hidden />
      <span>{text}</span>
      <span className="size-2 rounded-full" style={{ backgroundColor: targetColor }} aria-hidden />
    </button>
  );
}

interface EdgeEndHandleProps {
  /** Punto del borde, relativo al nodo. */
  at: DiagramPoint;
  size: { width: number; height: number };
  color: string;
  label: string;
  onPointerDown: (event: React.PointerEvent) => void;
}

/** Extremo de la línea elegida: se arrastra por el borde de su tabla. */
export function EdgeEndHandle({ at, size, color, label, onPointerDown }: EdgeEndHandleProps) {
  // El nodo recorta lo que sobresale, así que el botón se dibuja por dentro del borde.
  const inside = (value: number, max: number) =>
    Math.max(0, Math.min(max - HANDLE - 2 * CARD_INSET, value - CARD_INSET - HANDLE / 2));
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onPointerDown={onPointerDown}
      style={{
        left: inside(at.x, size.width),
        top: inside(at.y, size.height),
        width: HANDLE,
        height: HANDLE,
        backgroundColor: color,
      }}
      className="pointer-events-auto absolute cursor-grab touch-none rounded-full border-2 border-white shadow-md ring-2 ring-[#4F46E5]/70 active:cursor-grabbing dark:border-slate-950 dark:ring-cyan-400/80"
    />
  );
}
