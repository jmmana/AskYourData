import { getSmoothStepPath, Position } from "@xyflow/react";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";

export type DiagramEdgeSide = "top" | "bottom" | "left" | "right";

export const DIAGRAM_NODE_WIDTH = 288;
export const DIAGRAM_MAX_COLLAPSED_COLUMNS = 11;

export function estimateDiagramNodeHeight(colCount: number, hasDescription: boolean): number {
  const visible = Math.min(colCount, DIAGRAM_MAX_COLLAPSED_COLUMNS);
  const header = hasDescription ? 64 : 44;
  const footer = colCount > DIAGRAM_MAX_COLLAPSED_COLUMNS ? 30 : 0;
  return header + Math.max(visible, 1) * 28 + footer + 14;
}

export function resolveAutoEdgeSides(
  sourcePos: { x: number; y: number } | undefined,
  sourceHeight: number,
  targetPos: { x: number; y: number } | undefined,
  targetHeight: number,
  sameTable: boolean,
): { sourceSide: DiagramEdgeSide; targetSide: DiagramEdgeSide } {
  if (sameTable) {
    return { sourceSide: "right", targetSide: "top" };
  }
  if (!sourcePos || !targetPos) {
    return { sourceSide: "right", targetSide: "left" };
  }

  const sx = sourcePos.x + DIAGRAM_NODE_WIDTH / 2;
  const sy = sourcePos.y + sourceHeight / 2;
  const tx = targetPos.x + DIAGRAM_NODE_WIDTH / 2;
  const ty = targetPos.y + targetHeight / 2;
  const dx = tx - sx;
  const dy = ty - sy;

  const gapRight = targetPos.x - (sourcePos.x + DIAGRAM_NODE_WIDTH);
  const gapLeft = sourcePos.x - (targetPos.x + DIAGRAM_NODE_WIDTH);
  const gapBottom = targetPos.y - (sourcePos.y + sourceHeight);
  const gapTop = sourcePos.y - (targetPos.y + targetHeight);

  const horizGap = Math.max(gapRight, gapLeft);
  const vertGap = Math.max(gapBottom, gapTop);

  if (horizGap >= 24 && vertGap < 24) {
    return gapRight >= gapLeft
      ? { sourceSide: "right", targetSide: "left" }
      : { sourceSide: "left", targetSide: "right" };
  }
  if (vertGap >= 24 && horizGap < 24) {
    return gapBottom >= gapTop
      ? { sourceSide: "bottom", targetSide: "top" }
      : { sourceSide: "top", targetSide: "bottom" };
  }

  const normDx = Math.abs(dx) / DIAGRAM_NODE_WIDTH;
  const normDy = Math.abs(dy) / Math.max((sourceHeight + targetHeight) / 2, 120);

  if (normDx >= normDy) {
    return dx >= 0
      ? { sourceSide: "right", targetSide: "left" }
      : { sourceSide: "left", targetSide: "right" };
  }
  return dy >= 0
    ? { sourceSide: "bottom", targetSide: "top" }
    : { sourceSide: "top", targetSide: "bottom" };
}

export interface DiagramNodeRect {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

export function sideToPosition(side: DiagramEdgeSide): Position {
  switch (side) {
    case "top":
      return Position.Top;
    case "bottom":
      return Position.Bottom;
    case "left":
      return Position.Left;
    case "right":
      return Position.Right;
  }
}

export function projectPointToNodePerimeter(
  point: { x: number; y: number },
  rect: DiagramNodeRect,
): { side: DiagramEdgeSide; ratio: number } {
  const padX = Math.min(20, rect.width * 0.15);
  const padY = Math.min(18, rect.height * 0.12);
  const clampedX = Math.max(rect.x + padX, Math.min(rect.x + rect.width - padX, point.x));
  const clampedY = Math.max(rect.y + padY, Math.min(rect.y + rect.height - padY, point.y));

  const candidates: Array<{ side: DiagramEdgeSide; dist: number; ratio: number }> = [
    {
      side: "top",
      dist: Math.hypot(point.x - clampedX, point.y - rect.y),
      ratio: (clampedX - rect.x) / rect.width,
    },
    {
      side: "bottom",
      dist: Math.hypot(point.x - clampedX, point.y - (rect.y + rect.height)),
      ratio: (clampedX - rect.x) / rect.width,
    },
    {
      side: "left",
      dist: Math.hypot(point.x - rect.x, point.y - clampedY),
      ratio: (clampedY - rect.y) / rect.height,
    },
    {
      side: "right",
      dist: Math.hypot(point.x - (rect.x + rect.width), point.y - clampedY),
      ratio: (clampedY - rect.y) / rect.height,
    },
  ];

  candidates.sort((a, b) => a.dist - b.dist);
  const best = candidates[0]!;
  return {
    side: best.side,
    ratio: Math.round(Math.max(0.05, Math.min(0.95, best.ratio)) * 1000) / 1000,
  };
}

export function resolvePerimeterAnchorPoint(
  rect: DiagramNodeRect,
  side: DiagramEdgeSide,
  ratio: number,
): { x: number; y: number; position: Position } {
  const r = Math.max(0.05, Math.min(0.95, ratio));
  switch (side) {
    case "top":
      return { x: rect.x + rect.width * r, y: rect.y, position: Position.Top };
    case "bottom":
      return { x: rect.x + rect.width * r, y: rect.y + rect.height, position: Position.Bottom };
    case "left":
      return { x: rect.x, y: rect.y + rect.height * r, position: Position.Left };
    case "right":
      return { x: rect.x + rect.width, y: rect.y + rect.height * r, position: Position.Right };
  }
}

export function applyEdgeEndpointSlotOffset(
  point: { x: number; y: number },
  position: Position,
  rect: DiagramNodeRect | undefined,
  offsetPx: number,
): { x: number; y: number } {
  if (!offsetPx) return point;
  if (position === Position.Left || position === Position.Right) {
    const nextY = point.y + offsetPx;
    return {
      x: point.x,
      y: rect ? Math.max(rect.y + 14, Math.min(rect.y + rect.height - 14, nextY)) : nextY,
    };
  }
  const nextX = point.x + offsetPx;
  return {
    x: rect ? Math.max(rect.x + 18, Math.min(rect.x + rect.width - 18, nextX)) : nextX,
    y: point.y,
  };
}

function extractPolylineFromSvgPath(svgPath: string): Array<{ x: number; y: number }> {
  const tokens = svgPath.match(/[MLQmlq]|-?\d*\.?\d+(?:e[+-]?\d+)?/g);
  if (!tokens) return [];
  const points: Array<{ x: number; y: number }> = [];
  let i = 0;
  let cmd = "";
  while (i < tokens.length) {
    const token = tokens[i]!;
    if (/^[MLQmlq]$/.test(token)) {
      cmd = token;
      i += 1;
      continue;
    }
    if (cmd === "M" || cmd === "L") {
      const x = Number(tokens[i]);
      const y = Number(tokens[i + 1]);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        points.push({ x, y });
      }
      i += 2;
    } else if (cmd === "Q") {
      const cx = Number(tokens[i]);
      const cy = Number(tokens[i + 1]);
      const x = Number(tokens[i + 2]);
      const y = Number(tokens[i + 3]);
      const prev = points[points.length - 1];
      if (
        prev &&
        Number.isFinite(cx) &&
        Number.isFinite(cy) &&
        Number.isFinite(x) &&
        Number.isFinite(y)
      ) {
        points.push({
          x: 0.25 * prev.x + 0.5 * cx + 0.25 * x,
          y: 0.25 * prev.y + 0.5 * cy + 0.25 * y,
        });
        points.push({ x, y });
      }
      i += 4;
    } else {
      i += 1;
    }
  }
  return points;
}

function computeOverlapArea(
  cx: number,
  cy: number,
  halfW: number,
  halfH: number,
  rect: DiagramNodeRect,
  pad: number,
): number {
  const left = Math.max(cx - halfW, rect.x - pad);
  const right = Math.min(cx + halfW, rect.x + rect.width + pad);
  const top = Math.max(cy - halfH, rect.y - pad);
  const bottom = Math.min(cy + halfH, rect.y + rect.height + pad);
  if (right <= left || bottom <= top) return 0;
  return (right - left) * (bottom - top);
}

export function resolveClearEdgeLabelPosition(params: {
  edgePath: string;
  defaultX: number;
  defaultY: number;
  sourceX: number;
  sourceY: number;
  targetX: number;
  targetY: number;
  labelText: string;
  obstacles: DiagramNodeRect[];
}): { x: number; y: number } {
  const { edgePath, defaultX, defaultY, sourceX, sourceY, targetX, targetY, labelText, obstacles } =
    params;
  if (obstacles.length === 0) {
    return { x: defaultX, y: defaultY };
  }

  const badgeWidth = Math.max(88, Math.round(labelText.length * 6.4 + 34));
  const badgeHeight = 22;
  const halfW = badgeWidth / 2;
  const halfH = badgeHeight / 2;
  const pad = 10;

  const totalOverlap = (cx: number, cy: number) =>
    obstacles.reduce((sum, rect) => sum + computeOverlapArea(cx, cy, halfW, halfH, rect, pad), 0);

  if (totalOverlap(defaultX, defaultY) === 0) {
    return { x: defaultX, y: defaultY };
  }

  const poly = extractPolylineFromSvgPath(edgePath);
  if (poly.length < 2) {
    return { x: defaultX, y: defaultY };
  }

  const segLengths: number[] = [];
  let totalLen = 0;
  for (let i = 0; i < poly.length - 1; i++) {
    const dx = poly[i + 1]!.x - poly[i]!.x;
    const dy = poly[i + 1]!.y - poly[i]!.y;
    const len = Math.hypot(dx, dy);
    segLengths.push(len);
    totalLen += len;
  }
  if (totalLen < 40) {
    return { x: defaultX, y: defaultY };
  }

  const pointAtRatio = (ratio: number) => {
    const targetDist = ratio * totalLen;
    let acc = 0;
    for (let i = 0; i < segLengths.length; i++) {
      const len = segLengths[i]!;
      if (acc + len >= targetDist || i === segLengths.length - 1) {
        const localT = len > 0 ? (targetDist - acc) / len : 0;
        const a = poly[i]!;
        const b = poly[i + 1]!;
        return {
          x: a.x + (b.x - a.x) * localT,
          y: a.y + (b.y - a.y) * localT,
        };
      }
      acc += len;
    }
    return { x: defaultX, y: defaultY };
  };

  // Ordenar muestras desde el centro hacia los extremos para mover la etiqueta lo mínimo posible
  const ratios: number[] = [];
  for (let step = 0; step <= 26; step++) {
    ratios.push(0.1 + (step / 26) * 0.8);
  }
  ratios.sort((a, b) => Math.abs(a - 0.5) - Math.abs(b - 0.5));

  let bestPoint = { x: defaultX, y: defaultY };
  let bestScore = totalOverlap(defaultX, defaultY);

  for (const ratio of ratios) {
    const pt = pointAtRatio(ratio);
    const nearSource = Math.hypot(pt.x - sourceX, pt.y - sourceY) < 28;
    const nearTarget = Math.hypot(pt.x - targetX, pt.y - targetY) < 28;
    if (nearSource || nearTarget) continue;

    const overlap = totalOverlap(pt.x, pt.y);
    if (overlap === 0) {
      return pt;
    }
    if (overlap < bestScore) {
      bestScore = overlap;
      bestPoint = pt;
    }
  }

  return bestPoint;
}

function sideNormal(pos: Position): { dx: number; dy: number } {
  switch (pos) {
    case Position.Left:
      return { dx: -1, dy: 0 };
    case Position.Right:
      return { dx: 1, dy: 0 };
    case Position.Top:
      return { dx: 0, dy: -1 };
    case Position.Bottom:
      return { dx: 0, dy: 1 };
  }
}

function buildRoundedOrthogonalSvgPath(
  rawPoints: Array<{ x: number; y: number }>,
  radius = 14,
): string {
  const dedup: Array<{ x: number; y: number }> = [];
  for (const pt of rawPoints) {
    const prev = dedup[dedup.length - 1];
    if (!prev || Math.hypot(pt.x - prev.x, pt.y - prev.y) > 0.5) {
      dedup.push({ x: Math.round(pt.x * 10) / 10, y: Math.round(pt.y * 10) / 10 });
    }
  }
  // Eliminar puntos colineales intermedios
  const pts: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < dedup.length; i++) {
    const cur = dedup[i]!;
    if (i > 0 && i < dedup.length - 1) {
      const prev = pts[pts.length - 1]!;
      const next = dedup[i + 1]!;
      const sameX = Math.abs(prev.x - cur.x) < 0.5 && Math.abs(cur.x - next.x) < 0.5;
      const sameY = Math.abs(prev.y - cur.y) < 0.5 && Math.abs(cur.y - next.y) < 0.5;
      if (sameX || sameY) continue;
    }
    pts.push(cur);
  }

  if (pts.length === 0) return "";
  if (pts.length === 1) return `M ${pts[0]!.x} ${pts[0]!.y}`;

  const parts: string[] = [`M ${pts[0]!.x} ${pts[0]!.y}`];
  for (let i = 1; i < pts.length - 1; i++) {
    const prev = pts[i - 1]!;
    const cur = pts[i]!;
    const next = pts[i + 1]!;
    const v1x = cur.x - prev.x;
    const v1y = cur.y - prev.y;
    const v2x = next.x - cur.x;
    const v2y = next.y - cur.y;
    const len1 = Math.hypot(v1x, v1y);
    const len2 = Math.hypot(v2x, v2y);
    const r = Math.min(radius, len1 / 2, len2 / 2);
    if (r < 1 || len1 === 0 || len2 === 0) {
      parts.push(`L ${cur.x} ${cur.y}`);
      continue;
    }
    const p1x = cur.x - (v1x / len1) * r;
    const p1y = cur.y - (v1y / len1) * r;
    const p2x = cur.x + (v2x / len2) * r;
    const p2y = cur.y + (v2y / len2) * r;
    parts.push(`L ${p1x} ${p1y} Q ${cur.x} ${cur.y} ${p2x} ${p2y}`);
  }
  const last = pts[pts.length - 1]!;
  parts.push(`L ${last.x} ${last.y}`);
  return parts.join(" ");
}

export function buildCustomWaypointEdgePath(params: {
  sourceX: number;
  sourceY: number;
  sourcePosition: Position;
  targetX: number;
  targetY: number;
  targetPosition: Position;
  waypoint: { x: number; y: number };
}): [string, number, number] {
  const { sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition, waypoint } = params;
  const sVec = sideNormal(sourcePosition);
  const tVec = sideNormal(targetPosition);
  const stub = 24;

  const S = { x: sourceX, y: sourceY };
  const S1 = { x: sourceX + sVec.dx * stub, y: sourceY + sVec.dy * stub };
  const T1 = { x: targetX + tVec.dx * stub, y: targetY + tVec.dy * stub };
  const T = { x: targetX, y: targetY };
  const W = { x: Math.round(waypoint.x), y: Math.round(waypoint.y) };

  const sHoriz = sVec.dx !== 0;
  const tHoriz = tVec.dx !== 0;
  const points: Array<{ x: number; y: number }> = [S, S1];

  if (sHoriz && tHoriz) {
    const outsideY = W.y < Math.min(S1.y, T1.y) - 12 || W.y > Math.max(S1.y, T1.y) + 12;
    if (outsideY) {
      points.push({ x: S1.x, y: W.y }, W, { x: T1.x, y: W.y });
    } else {
      if ((W.x - S1.x) * sVec.dx >= 0) {
        points.push({ x: W.x, y: S1.y });
      } else {
        points.push({ x: S1.x, y: W.y });
      }
      points.push(W);
      if ((W.x - T1.x) * tVec.dx >= 0) {
        points.push({ x: W.x, y: T1.y });
      } else {
        points.push({ x: T1.x, y: W.y });
      }
    }
  } else if (!sHoriz && !tHoriz) {
    const outsideX = W.x < Math.min(S1.x, T1.x) - 12 || W.x > Math.max(S1.x, T1.x) + 12;
    if (outsideX) {
      points.push({ x: W.x, y: S1.y }, W, { x: W.x, y: T1.y });
    } else {
      if ((W.y - S1.y) * sVec.dy >= 0) {
        points.push({ x: S1.x, y: W.y });
      } else {
        points.push({ x: W.x, y: S1.y });
      }
      points.push(W);
      if ((W.y - T1.y) * tVec.dy >= 0) {
        points.push({ x: T1.x, y: W.y });
      } else {
        points.push({ x: W.x, y: T1.y });
      }
    }
  } else {
    if (sHoriz) {
      points.push(
        (W.x - S1.x) * sVec.dx >= 0 ? { x: W.x, y: S1.y } : { x: S1.x, y: W.y },
      );
    } else {
      points.push(
        (W.y - S1.y) * sVec.dy >= 0 ? { x: S1.x, y: W.y } : { x: W.x, y: S1.y },
      );
    }
    points.push(W);
    if (tHoriz) {
      points.push(
        (W.x - T1.x) * tVec.dx >= 0 ? { x: W.x, y: T1.y } : { x: T1.x, y: W.y },
      );
    } else {
      points.push(
        (W.y - T1.y) * tVec.dy >= 0 ? { x: T1.x, y: W.y } : { x: W.x, y: T1.y },
      );
    }
  }

  points.push(T1, T);
  return [buildRoundedOrthogonalSvgPath(points), W.x, W.y];
}

export interface ExportableColumn {
  name: string;
  type?: string | null;
  role?: string;
  description?: string | null;
  isPk: boolean;
  isFk: boolean;
  isLinked: boolean;
}

export interface ExportableNode {
  id: string;
  x: number;
  y: number;
  width: number;
  height: number;
  tableName: string;
  description?: string | null;
  columns: ExportableColumn[];
  accent: SchemaTableColorTheme;
  accentColor: string;
}

export interface ExportableEdge {
  sourceX: number;
  sourceY: number;
  targetX: number;
  targetY: number;
  sourcePosition: Position;
  targetPosition: Position;
  sourceColor: string;
  targetColor: string;
  labelText?: string;
  edgeIndex: number;
  waypoint?: { x: number; y: number } | null;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

export function resolveHandleAnchorPoint(
  node: ExportableNode,
  handleId: string | null | undefined,
  kind: "source" | "target",
): { x: number; y: number; position: Position } {
  const parts = (handleId ?? "").split(":");
  const side = (parts[1] as DiagramEdgeSide | undefined) ?? (kind === "source" ? "right" : "left");
  const colName = parts.slice(2).join(":");

  if (side === "top") {
    return {
      x: node.x + node.width * (kind === "target" ? 0.44 : 0.56),
      y: node.y,
      position: Position.Top,
    };
  }
  if (side === "bottom") {
    return {
      x: node.x + node.width * (kind === "target" ? 0.44 : 0.56),
      y: node.y + node.height,
      position: Position.Bottom,
    };
  }

  const headerH = node.description ? 64 : 44;
  const colIdx = node.columns.findIndex((c) => c.name === colName);
  const y =
    colIdx >= 0 && colIdx < DIAGRAM_MAX_COLLAPSED_COLUMNS
      ? node.y + headerH + colIdx * 28 + 14
      : node.y + 22;

  if (side === "left") {
    return { x: node.x, y, position: Position.Left };
  }
  return { x: node.x + node.width, y, position: Position.Right };
}

export async function exportDiagramAsPng(params: {
  nodes: ExportableNode[];
  edges: ExportableEdge[];
  isDark: boolean;
  filename?: string;
}): Promise<boolean> {
  const { nodes, edges, isDark, filename = "esquema-er.png" } = params;
  if (typeof document === "undefined" || nodes.length === 0) return false;

  const pad = 64;
  const minX = Math.min(...nodes.map((n) => n.x)) - pad;
  const minY = Math.min(...nodes.map((n) => n.y)) - pad;
  const maxX = Math.max(...nodes.map((n) => n.x + n.width)) + pad;
  const maxY = Math.max(...nodes.map((n) => n.y + n.height)) + pad;
  const width = Math.max(600, Math.ceil(maxX - minX));
  const height = Math.max(400, Math.ceil(maxY - minY));

  const scale = 2;
  const canvas = document.createElement("canvas");
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;

  ctx.scale(scale, scale);

  // Fondo y cuadrícula sutil
  ctx.fillStyle = isDark ? "#0B1220" : "#F8FAFC";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = isDark ? "#1E293B" : "#CBD5E1";
  for (let gx = 20; gx < width; gx += 20) {
    for (let gy = 20; gy < height; gy += 20) {
      ctx.beginPath();
      ctx.arc(gx, gy, 1, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.save();
  ctx.translate(-minX, -minY);

  const nodeRects: DiagramNodeRect[] = nodes.map((n) => ({
    id: n.id,
    x: n.x,
    y: n.y,
    width: n.width,
    height: n.height,
  }));

  const pendingLabels: Array<{
    x: number;
    y: number;
    labelText: string;
    sourceColor: string;
    targetColor: string;
  }> = [];

  // Conexiones de dos colores (origen -> destino)
  for (const edge of edges) {
    const [edgePath, defaultLabelX, defaultLabelY] = edge.waypoint
      ? buildCustomWaypointEdgePath({
          sourceX: edge.sourceX,
          sourceY: edge.sourceY,
          sourcePosition: edge.sourcePosition,
          targetX: edge.targetX,
          targetY: edge.targetY,
          targetPosition: edge.targetPosition,
          waypoint: edge.waypoint,
        })
      : getSmoothStepPath({
          sourceX: edge.sourceX,
          sourceY: edge.sourceY,
          sourcePosition: edge.sourcePosition,
          targetX: edge.targetX,
          targetY: edge.targetY,
          targetPosition: edge.targetPosition,
          borderRadius: 16,
          offset: 22 + (edge.edgeIndex % 3) * 10,
        });

    const grad = ctx.createLinearGradient(edge.sourceX, edge.sourceY, edge.targetX, edge.targetY);
    grad.addColorStop(0, edge.sourceColor);
    grad.addColorStop(0.48, edge.sourceColor);
    grad.addColorStop(0.52, edge.targetColor);
    grad.addColorStop(1, edge.targetColor);

    if (typeof Path2D !== "undefined") {
      const p2d = new Path2D(edgePath);
      ctx.save();
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.4;
      ctx.setLineDash([8, 4]);
      ctx.stroke(p2d);
      ctx.restore();
    } else {
      ctx.save();
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(edge.sourceX, edge.sourceY);
      ctx.lineTo(edge.targetX, edge.targetY);
      ctx.stroke();
      ctx.restore();
    }

    // Flecha en el extremo destino
    const arrowLen = 9;
    let angle = 0;
    if (edge.targetPosition === Position.Left) angle = 0;
    else if (edge.targetPosition === Position.Right) angle = Math.PI;
    else if (edge.targetPosition === Position.Top) angle = Math.PI / 2;
    else if (edge.targetPosition === Position.Bottom) angle = -Math.PI / 2;

    ctx.save();
    ctx.translate(edge.targetX, edge.targetY);
    ctx.rotate(angle);
    ctx.fillStyle = edge.targetColor;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-arrowLen, -4.5);
    ctx.lineTo(-arrowLen, 4.5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    if (edge.labelText) {
      const clearPos = edge.waypoint
        ? { x: defaultLabelX, y: defaultLabelY }
        : resolveClearEdgeLabelPosition({
            edgePath,
            defaultX: defaultLabelX,
            defaultY: defaultLabelY,
            sourceX: edge.sourceX,
            sourceY: edge.sourceY,
            targetX: edge.targetX,
            targetY: edge.targetY,
            labelText: edge.labelText,
            obstacles: nodeRects,
          });
      pendingLabels.push({
        x: clearPos.x,
        y: clearPos.y,
        labelText: edge.labelText,
        sourceColor: edge.sourceColor,
        targetColor: edge.targetColor,
      });
    }
  }

  // Tarjetas de tablas
  for (const node of nodes) {
    const visibleCols = node.columns.slice(0, DIAGRAM_MAX_COLLAPSED_COLUMNS);
    const headerH = node.description ? 64 : 44;

    ctx.save();
    ctx.shadowColor = isDark ? "rgba(0,0,0,0.45)" : "rgba(15,23,42,0.08)";
    ctx.shadowBlur = 12;
    ctx.shadowOffsetY = 3;
    drawRoundedRect(ctx, node.x, node.y, node.width, node.height, 12);
    ctx.fillStyle = isDark ? "#0F172A" : "#FFFFFF";
    ctx.fill();
    ctx.restore();

    drawRoundedRect(ctx, node.x, node.y, node.width, node.height, 12);
    ctx.strokeStyle = node.accentColor;
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Cabecera teñida
    ctx.save();
    drawRoundedRect(ctx, node.x, node.y, node.width, node.height, 12);
    ctx.clip();
    ctx.fillStyle = isDark ? `${node.accentColor}24` : `${node.accentColor}14`;
    ctx.fillRect(node.x, node.y, node.width, headerH);
    ctx.strokeStyle = isDark ? "#1E293B" : "#E2E8F0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(node.x, node.y + headerH);
    ctx.lineTo(node.x + node.width, node.y + headerH);
    ctx.stroke();

    // Punto + nombre tabla + conteo
    ctx.fillStyle = node.accentColor;
    ctx.beginPath();
    ctx.arc(node.x + 16, node.y + 22, 4.5, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = isDark ? "#F8FAFC" : "#0F172A";
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(node.tableName, node.x + 28, node.y + 22);

    ctx.fillStyle = isDark ? "#94A3B8" : "#64748B";
    ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${node.columns.length} col`, node.x + node.width - 12, node.y + 22);

    if (node.description) {
      ctx.fillStyle = isDark ? "#94A3B8" : "#475569";
      ctx.font = "400 10.5px system-ui, -apple-system, sans-serif";
      ctx.textAlign = "left";
      const desc =
        node.description.length > 44
          ? `${node.description.slice(0, 41)}…`
          : node.description;
      ctx.fillText(desc, node.x + 12, node.y + 44);
    }

    // Filas de columnas
    visibleCols.forEach((col, idx) => {
      const cy = node.y + headerH + idx * 28;
      if (col.isLinked) {
        ctx.fillStyle = isDark ? `${node.accentColor}16` : `${node.accentColor}0D`;
        ctx.fillRect(node.x, cy, node.width, 28);
      }
      if (idx > 0) {
        ctx.strokeStyle = isDark ? "#1E293B" : "#F1F5F9";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(node.x, cy);
        ctx.lineTo(node.x + node.width, cy);
        ctx.stroke();
      }

      ctx.fillStyle = col.isPk
        ? "#F59E0B"
        : col.isFk
          ? node.accentColor
          : isDark
            ? "#475569"
            : "#CBD5E1";
      ctx.beginPath();
      ctx.arc(node.x + 15, cy + 14, col.isPk || col.isFk ? 3 : 2, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle =
        col.isPk || col.isFk
          ? isDark
            ? "#F8FAFC"
            : "#0F172A"
          : isDark
            ? "#CBD5E1"
            : "#334155";
      ctx.font = `${col.isPk || col.isFk ? "600" : "400"} 11px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textAlign = "left";
      ctx.fillText(col.name, node.x + 26, cy + 14);

      if (col.description?.trim()) {
        ctx.fillStyle = "#4F46E5";
        ctx.beginPath();
        ctx.arc(node.x + node.width - 14, cy + 14, 3, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.fillStyle = isDark ? "#94A3B8" : "#64748B";
      ctx.font = "400 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.fillText(col.type ?? col.role ?? "", node.x + node.width - 24, cy + 14);
    });
    ctx.restore();
  }

  // Etiquetas de relaciones dibujadas encima en zonas despejadas
  for (const lbl of pendingLabels) {
    ctx.save();
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const textW = ctx.measureText(lbl.labelText).width;
    const boxW = textW + 28;
    const boxH = 20;
    drawRoundedRect(ctx, lbl.x - boxW / 2, lbl.y - boxH / 2, boxW, boxH, 6);
    ctx.fillStyle = isDark ? "#0F172A" : "#FFFFFF";
    ctx.fill();
    ctx.strokeStyle = isDark ? "#334155" : "#E2E8F0";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = lbl.sourceColor;
    ctx.beginPath();
    ctx.arc(lbl.x - boxW / 2 + 8, lbl.y, 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = isDark ? "#E2E8F0" : "#334155";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(lbl.labelText, lbl.x, lbl.y + 0.5);

    ctx.fillStyle = lbl.targetColor;
    ctx.beginPath();
    ctx.arc(lbl.x + boxW / 2 - 8, lbl.y, 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  ctx.restore();

  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((result) => resolve(result), "image/png"),
  );
  if (!blob) return false;

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  return true;
}
