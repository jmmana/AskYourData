import type { DiagramPoint, DiagramRect } from "@warlockcode/warui-core";
import type { EdgeSide } from "@/lib/diagramLayout";

const between = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

/** El punto del borde de una tabla más cercano al cursor: su lado y a qué altura de ese lado. */
export function projectToPerimeter(
  point: DiagramPoint,
  rect: DiagramRect,
): { side: EdgeSide; ratio: number } {
  const padX = Math.min(20, rect.width * 0.15);
  const padY = Math.min(18, rect.height * 0.12);
  const x = between(point.x, rect.x + padX, rect.x + rect.width - padX);
  const y = between(point.y, rect.y + padY, rect.y + rect.height - padY);
  const alongX = (x - rect.x) / rect.width;
  const alongY = (y - rect.y) / rect.height;
  const candidates: Array<[EdgeSide, number, number]> = [
    ["top", Math.hypot(point.x - x, point.y - rect.y), alongX],
    ["bottom", Math.hypot(point.x - x, point.y - rect.y - rect.height), alongX],
    ["left", Math.hypot(point.x - rect.x, point.y - y), alongY],
    ["right", Math.hypot(point.x - rect.x - rect.width, point.y - y), alongY],
  ];
  const [side, , ratio] = candidates.reduce((best, next) => (next[1] < best[1] ? next : best));
  return { side, ratio: Math.round(between(ratio, 0.05, 0.95) * 1000) / 1000 };
}

/** El punto, relativo al nodo, que corresponde a un lado y una altura guardados. */
export function perimeterPoint(
  size: { width: number; height: number },
  side: EdgeSide,
  ratio: number,
): DiagramPoint {
  const r = between(ratio, 0.05, 0.95);
  if (side === "top" || side === "bottom")
    return { x: size.width * r, y: side === "top" ? 0 : size.height };
  return { x: side === "left" ? 0 : size.width, y: size.height * r };
}
