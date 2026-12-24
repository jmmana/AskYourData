/** Disposición del diagrama en este navegador, por fuente de datos. */
import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";

export type LayoutMode = "flow" | "grid";
export type EdgeSide = "top" | "bottom" | "left" | "right";

export interface EdgeSidePreference {
  sourceSide?: EdgeSide;
  targetSide?: EdgeSide;
  sourceRatio?: number;
  targetRatio?: number;
}

const DIAGRAM_LAYOUT_STORAGE_PREFIX = "askyourdata.diagramLayout.";

export interface StoredDiagramLayout {
  layoutMode?: LayoutMode;
  positions?: Record<string, { x: number; y: number }>;
  edgeSides?: Record<string, EdgeSidePreference>;
  /** Puntos por los que pasa cada conexión, en orden. */
  edgeWaypoints?: Record<string, Point[]>;
}

interface Point {
  x: number;
  y: number;
}

function toPoint(value: unknown): Point[] {
  const { x, y } = (value ?? {}) as Partial<Point>;
  return Number.isFinite(x) && Number.isFinite(y) ? [{ x: Math.round(x!), y: Math.round(y!) }] : [];
}

function isValidEdgeSide(value: unknown): value is EdgeSide {
  return value === "top" || value === "bottom" || value === "left" || value === "right";
}

export function makeRelationKey(rel: SemanticRelationshipSummary): string {
  return `${rel.from.trim()}->${rel.to.trim()}`;
}

export function resolveDiagramStorageKey(
  storageKey: string | undefined,
  tables: SemanticTableSummary[],
): string {
  if (storageKey && storageKey.trim() !== "") {
    return `${DIAGRAM_LAYOUT_STORAGE_PREFIX}${storageKey.trim()}`;
  }
  const fingerprint = tables
    .map((t) => t.name)
    .slice()
    .sort()
    .join(",");
  return `${DIAGRAM_LAYOUT_STORAGE_PREFIX}schema:${fingerprint || "default"}`;
}

export function readStoredLayout(key: string): StoredDiagramLayout | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object") return null;
    const obj = parsed as Record<string, unknown>;
    const layoutMode =
      obj.layoutMode === "flow" || obj.layoutMode === "grid" ? obj.layoutMode : undefined;
    const positions: Record<string, Point> = {};
    for (const [name, saved] of Object.entries(obj.positions ?? {})) {
      const [point] = toPoint(saved);
      if (point) positions[name] = point;
    }
    const edgeSides: Record<string, EdgeSidePreference> = {};
    if (obj.edgeSides && typeof obj.edgeSides === "object") {
      for (const [relKey, pref] of Object.entries(obj.edgeSides as Record<string, unknown>)) {
        if (pref && typeof pref === "object") {
          const p = pref as {
            sourceSide?: unknown;
            targetSide?: unknown;
            sourceRatio?: unknown;
            targetRatio?: unknown;
          };
          const nextPref: EdgeSidePreference = {};
          if (isValidEdgeSide(p.sourceSide)) nextPref.sourceSide = p.sourceSide;
          if (isValidEdgeSide(p.targetSide)) nextPref.targetSide = p.targetSide;
          if (typeof p.sourceRatio === "number" && Number.isFinite(p.sourceRatio)) {
            nextPref.sourceRatio = Math.max(0.05, Math.min(0.95, p.sourceRatio));
          }
          if (typeof p.targetRatio === "number" && Number.isFinite(p.targetRatio)) {
            nextPref.targetRatio = Math.max(0.05, Math.min(0.95, p.targetRatio));
          }
          if (
            nextPref.sourceSide ||
            nextPref.targetSide ||
            nextPref.sourceRatio != null ||
            nextPref.targetRatio != null
          ) {
            edgeSides[relKey] = nextPref;
          }
        }
      }
    }
    const edgeWaypoints: Record<string, Point[]> = {};
    for (const [relKey, saved] of Object.entries(obj.edgeWaypoints ?? {})) {
      // Las disposiciones guardadas antes tenían un solo punto por conexión.
      const points = (Array.isArray(saved) ? saved : [saved]).flatMap(toPoint);
      if (points.length > 0) edgeWaypoints[relKey] = points;
    }
    return { layoutMode, positions, edgeSides, edgeWaypoints };
  } catch {
    return null;
  }
}

export function writeStoredLayout(key: string, payload: StoredDiagramLayout): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(payload));
  } catch {
    // Ignorar errores de cuota o modo privado.
  }
}
