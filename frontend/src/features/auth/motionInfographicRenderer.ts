import type { Locale } from "@/lib/i18n";

export const INFOGRAPHIC_WIDTH = 1920;
export const INFOGRAPHIC_HEIGHT = 1080;
export const INFOGRAPHIC_DURATION_SEC = 14;
export const INFOGRAPHIC_REST_SEC = 10;
export const INFOGRAPHIC_CYCLE_SEC = INFOGRAPHIC_DURATION_SEC + INFOGRAPHIC_REST_SEC;
export const INFOGRAPHIC_FPS = 30;

export interface InfographicStep {
  id: number;
  startSec: number;
  endSec: number;
  color: string;
  labelEs: string;
  labelEn: string;
}

export const INFOGRAPHIC_STEPS: InfographicStep[] = [
  {
    id: 1,
    startSec: 0,
    endSec: 2,
    color: "#38bdf8",
    labelEs: "1. Pregunta del usuario",
    labelEn: "1. User question",
  },
  {
    id: 2,
    startSec: 2,
    endSec: 4,
    color: "#22d3ee",
    labelEs: "2. Diagrama Entidad-Relación",
    labelEn: "2. Entity-Relationship Diagram",
  },
  {
    id: 3,
    startSec: 4,
    endSec: 6,
    color: "#c084fc",
    labelEs: "3. Retorno de SQL",
    labelEn: "3. SQL generation",
  },
  {
    id: 4,
    startSec: 6,
    endSec: 8,
    color: "#fb923c",
    labelEs: "4. Servidor DB",
    labelEn: "4. DB Server execution",
  },
  {
    id: 5,
    startSec: 8,
    endSec: 10,
    color: "#2dd4bf",
    labelEs: "5. Retorno de datos",
    labelEn: "5. Data stream return",
  },
  {
    id: 6,
    startSec: 10,
    endSec: 14,
    color: "#34d399",
    labelEs: "6. Tabla y gráfico",
    labelEn: "6. Table & chart",
  },
];

export interface RenderOptions {
  dynamicCamera?: boolean;
  locale?: Locale;
}

interface Point {
  x: number;
  y: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function rangeProgress(t: number, start: number, end: number): number {
  if (end <= start) return t >= end ? 1 : 0;
  return clamp01((t - start) / (end - start));
}

function easeOutCubic(x: number): number {
  const c = clamp01(x);
  return 1 - Math.pow(1 - c, 3);
}

function easeInOutCubic(x: number): number {
  const c = clamp01(x);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

function easeOutBack(x: number): number {
  const c = clamp01(x);
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
}

function roundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

interface CameraKeyframe {
  t: number;
  zoom: number;
  fx: number;
  fy: number;
}

const CAMERA_KEYFRAMES: CameraKeyframe[] = [
  { t: 0.0, zoom: 1.05, fx: 720, fy: 640 },
  { t: 1.8, zoom: 1.09, fx: 560, fy: 500 },
  { t: 3.1, zoom: 1.11, fx: 1030, fy: 280 },
  { t: 5.1, zoom: 1.09, fx: 770, fy: 470 },
  { t: 7.3, zoom: 1.11, fx: 1410, fy: 600 },
  { t: 9.2, zoom: 1.07, fx: 1120, fy: 770 },
  { t: 11.4, zoom: 1.09, fx: 540, fy: 730 },
  { t: 13.1, zoom: 1.0, fx: 960, fy: 540 },
  { t: 14.0, zoom: 1.0, fx: 960, fy: 540 },
];

function sampleCamera(t: number): { zoom: number; fx: number; fy: number } {
  if (t <= CAMERA_KEYFRAMES[0].t) return CAMERA_KEYFRAMES[0];
  const last = CAMERA_KEYFRAMES[CAMERA_KEYFRAMES.length - 1];
  if (t >= last.t) return last;

  for (let i = 0; i < CAMERA_KEYFRAMES.length - 1; i++) {
    const a = CAMERA_KEYFRAMES[i];
    const b = CAMERA_KEYFRAMES[i + 1];
    if (t >= a.t && t <= b.t) {
      const k = easeInOutCubic((t - a.t) / (b.t - a.t));
      return {
        zoom: a.zoom + (b.zoom - a.zoom) * k,
        fx: a.fx + (b.fx - a.fx) * k,
        fy: a.fy + (b.fy - a.fy) * k,
      };
    }
  }
  return last;
}

interface PolySegment {
  type: "line" | "quad";
  p0: Point;
  p1: Point;
  ctrl?: Point;
  length: number;
}

function buildRoundedPolylineSegments(points: Point[], radius: number): {
  segments: PolySegment[];
  totalLength: number;
} {
  const segments: PolySegment[] = [];
  if (points.length < 2) return { segments, totalLength: 0 };

  let cursor = points[0];
  for (let i = 1; i < points.length; i++) {
    const curr = points[i];
    if (i < points.length - 1) {
      const next = points[i + 1];
      const dx1 = curr.x - cursor.x;
      const dy1 = curr.y - cursor.y;
      const len1 = Math.hypot(dx1, dy1);

      const dx2 = next.x - curr.x;
      const dy2 = next.y - curr.y;
      const len2 = Math.hypot(dx2, dy2);

      const r = Math.min(radius, len1 * 0.45, len2 * 0.45);
      const enter: Point = {
        x: curr.x - (dx1 / (len1 || 1)) * r,
        y: curr.y - (dy1 / (len1 || 1)) * r,
      };
      const exit: Point = {
        x: curr.x + (dx2 / (len2 || 1)) * r,
        y: curr.y + (dy2 / (len2 || 1)) * r,
      };

      const lineLen = Math.hypot(enter.x - cursor.x, enter.y - cursor.y);
      if (lineLen > 0.5) {
        segments.push({ type: "line", p0: cursor, p1: enter, length: lineLen });
      }
      const quadLen = Math.PI * 0.5 * r;
      segments.push({ type: "quad", p0: enter, p1: exit, ctrl: curr, length: Math.max(1, quadLen) });
      cursor = exit;
    } else {
      const lineLen = Math.hypot(curr.x - cursor.x, curr.y - cursor.y);
      if (lineLen > 0.5) {
        segments.push({ type: "line", p0: cursor, p1: curr, length: lineLen });
      }
    }
  }

  const totalLength = segments.reduce((acc, s) => acc + s.length, 0);
  return { segments, totalLength };
}

function samplePolylineAt(
  segments: PolySegment[],
  totalLength: number,
  u: number,
): { x: number; y: number; angle: number } {
  const target = clamp01(u) * totalLength;
  let acc = 0;
  for (const seg of segments) {
    if (acc + seg.length >= target || seg === segments[segments.length - 1]) {
      const localU = clamp01((target - acc) / (seg.length || 1));
      if (seg.type === "line") {
        return {
          x: seg.p0.x + (seg.p1.x - seg.p0.x) * localU,
          y: seg.p0.y + (seg.p1.y - seg.p0.y) * localU,
          angle: Math.atan2(seg.p1.y - seg.p0.y, seg.p1.x - seg.p0.x),
        };
      }
      const ctrl = seg.ctrl ?? seg.p0;
      const inv = 1 - localU;
      const x = inv * inv * seg.p0.x + 2 * inv * localU * ctrl.x + localU * localU * seg.p1.x;
      const y = inv * inv * seg.p0.y + 2 * inv * localU * ctrl.y + localU * localU * seg.p1.y;
      const tx = 2 * inv * (ctrl.x - seg.p0.x) + 2 * localU * (seg.p1.x - ctrl.x);
      const ty = 2 * inv * (ctrl.y - seg.p0.y) + 2 * localU * (seg.p1.y - ctrl.y);
      return { x, y, angle: Math.atan2(ty, tx) };
    }
    acc += seg.length;
  }
  return { x: 0, y: 0, angle: 0 };
}

function strokePartialPolyline(
  ctx: CanvasRenderingContext2D,
  segments: PolySegment[],
  totalLength: number,
  progress: number,
): { x: number; y: number; angle: number } {
  const target = clamp01(progress) * totalLength;
  if (segments.length === 0 || target <= 0) {
    return samplePolylineAt(segments, totalLength, 0);
  }

  ctx.beginPath();
  ctx.moveTo(segments[0].p0.x, segments[0].p0.y);

  let acc = 0;
  for (const seg of segments) {
    if (acc >= target) break;
    const remaining = target - acc;
    const frac = clamp01(remaining / (seg.length || 1));

    if (seg.type === "line") {
      if (frac >= 1) {
        ctx.lineTo(seg.p1.x, seg.p1.y);
      } else {
        ctx.lineTo(
          seg.p0.x + (seg.p1.x - seg.p0.x) * frac,
          seg.p0.y + (seg.p1.y - seg.p0.y) * frac,
        );
      }
    } else {
      const ctrl = seg.ctrl ?? seg.p0;
      if (frac >= 1) {
        ctx.quadraticCurveTo(ctrl.x, ctrl.y, seg.p1.x, seg.p1.y);
      } else {
        // Subdivide quadratic curve via De Casteljau at frac
        const q0x = seg.p0.x + (ctrl.x - seg.p0.x) * frac;
        const q0y = seg.p0.y + (ctrl.y - seg.p0.y) * frac;
        const q1x = ctrl.x + (seg.p1.x - ctrl.x) * frac;
        const q1y = ctrl.y + (seg.p1.y - ctrl.y) * frac;
        const bx = q0x + (q1x - q0x) * frac;
        const by = q0y + (q1y - q0y) * frac;
        ctx.quadraticCurveTo(q0x, q0y, bx, by);
      }
    }
    acc += seg.length;
  }
  ctx.stroke();
  return samplePolylineAt(segments, totalLength, progress);
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  angle: number,
  size: number,
  color: string,
  alpha = 1,
): void {
  if (alpha <= 0.01) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.fillStyle = color;
  ctx.shadowColor = color;
  ctx.shadowBlur = 14;
  ctx.beginPath();
  ctx.moveTo(size * 0.65, 0);
  ctx.lineTo(-size * 0.55, -size * 0.52);
  ctx.lineTo(-size * 0.25, 0);
  ctx.lineTo(-size * 0.55, size * 0.52);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function drawNeonBadge(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  accentColor: string,
  alpha: number,
  glowStrength = 1,
  align: "left" | "center" = "left",
): void {
  if (alpha <= 0.01) return;
  ctx.save();
  ctx.globalAlpha *= clamp01(alpha);
  ctx.font = '600 18px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  const metrics = ctx.measureText(text);
  const padX = 16;
  const w = metrics.width + padX * 2;
  const h = 36;
  const bx = align === "center" ? x - w / 2 : x;
  const by = y;

  ctx.shadowColor = accentColor;
  ctx.shadowBlur = 16 * glowStrength;
  roundedRectPath(ctx, bx, by, w, h, 8);
  ctx.fillStyle = "rgba(10, 23, 46, 0.92)";
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = accentColor;
  ctx.stroke();

  ctx.shadowBlur = 0;
  ctx.fillStyle = "#f1f5f9";
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(text, bx + padX, by + h / 2 + 0.5);
  ctx.restore();
}

const PARTICLES = Array.from({ length: 34 }, (_, i) => {
  const seed = (i * 9301 + 49297) % 233280;
  const rx = seed / 233280;
  const ry = ((i * 7919 + 17389) % 199999) / 199999;
  return {
    x: rx * INFOGRAPHIC_WIDTH,
    y: ry * INFOGRAPHIC_HEIGHT,
    r: 1.3 + (i % 3) * 0.9,
    speedX: 8 + (i % 5) * 4,
    phase: i * 0.7,
    cyan: i % 2 === 0,
  };
});

function drawBackground(ctx: CanvasRenderingContext2D, t: number): void {
  // Base deep marine-tech gradient
  const bgGrad = ctx.createLinearGradient(0, 0, INFOGRAPHIC_WIDTH, INFOGRAPHIC_HEIGHT);
  bgGrad.addColorStop(0, "#081224");
  bgGrad.addColorStop(0.5, "#0d1c36");
  bgGrad.addColorStop(1, "#071122");
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, INFOGRAPHIC_WIDTH, INFOGRAPHIC_HEIGHT);

  // Subtle ambient cybernetic radial lights
  const rad1 = ctx.createRadialGradient(340, 260, 20, 340, 260, 620);
  rad1.addColorStop(0, "rgba(37, 99, 235, 0.17)");
  rad1.addColorStop(1, "rgba(37, 99, 235, 0)");
  ctx.fillStyle = rad1;
  ctx.fillRect(0, 0, INFOGRAPHIC_WIDTH, INFOGRAPHIC_HEIGHT);

  const rad2 = ctx.createRadialGradient(1480, 560, 20, 1480, 560, 580);
  rad2.addColorStop(0, "rgba(6, 182, 212, 0.14)");
  rad2.addColorStop(1, "rgba(6, 182, 212, 0)");
  ctx.fillStyle = rad2;
  ctx.fillRect(0, 0, INFOGRAPHIC_WIDTH, INFOGRAPHIC_HEIGHT);

  // Tech grid lines
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.075)";
  ctx.lineWidth = 1;
  const step = 64;
  ctx.beginPath();
  for (let gx = 0; gx <= INFOGRAPHIC_WIDTH; gx += step) {
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, INFOGRAPHIC_HEIGHT);
  }
  for (let gy = 0; gy <= INFOGRAPHIC_HEIGHT; gy += step) {
    ctx.moveTo(0, gy);
    ctx.lineTo(INFOGRAPHIC_WIDTH, gy);
  }
  ctx.stroke();

  // Subtle brighter crosshairs at major intersections
  ctx.strokeStyle = "rgba(125, 211, 252, 0.14)";
  ctx.beginPath();
  for (let gx = step * 3; gx < INFOGRAPHIC_WIDTH; gx += step * 3) {
    for (let gy = step * 3; gy < INFOGRAPHIC_HEIGHT; gy += step * 3) {
      ctx.moveTo(gx - 5, gy);
      ctx.lineTo(gx + 5, gy);
      ctx.moveTo(gx, gy - 5);
      ctx.lineTo(gx, gy + 5);
    }
  }
  ctx.stroke();

  // Drifting subtle data micro-particles
  for (const p of PARTICLES) {
    const px = (p.x + t * p.speedX) % INFOGRAPHIC_WIDTH;
    const py = p.y + Math.sin(t * 0.9 + p.phase) * 8;
    const alpha = 0.18 + 0.28 * (0.5 + 0.5 * Math.sin(t * 1.8 + p.phase));
    ctx.fillStyle = p.cyan ? `rgba(56, 189, 248, ${alpha})` : `rgba(129, 140, 248, ${alpha})`;
    ctx.beginPath();
    ctx.arc(px, py, p.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawUserAvatar(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(30, 58, 108, 0.85)";
  ctx.fill();
  ctx.strokeStyle = "rgba(96, 165, 250, 0.45)";
  ctx.lineWidth = 1.4;
  ctx.stroke();

  ctx.fillStyle = "#93c5fd";
  ctx.beginPath();
  ctx.arc(cx, cy - r * 0.18, r * 0.28, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.arc(cx, cy + r * 0.45, r * 0.45, Math.PI * 1.12, Math.PI * 1.88);
  ctx.fill();
  ctx.restore();
}

function drawBotAvatar(ctx: CanvasRenderingContext2D, cx: number, cy: number, r: number): void {
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = "rgba(18, 45, 78, 0.9)";
  ctx.fill();
  ctx.strokeStyle = "rgba(34, 211, 238, 0.55)";
  ctx.lineWidth = 1.4;
  ctx.stroke();

  // Mini speech bubble lines
  ctx.strokeStyle = "#67e8f9";
  ctx.lineWidth = 1.8;
  roundedRectPath(ctx, cx - r * 0.45, cy - r * 0.34, r * 0.9, r * 0.62, 4);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - r * 0.22, cy - r * 0.08);
  ctx.lineTo(cx + r * 0.22, cy - r * 0.08);
  ctx.moveTo(cx - r * 0.22, cy + r * 0.1);
  ctx.lineTo(cx + r * 0.08, cy + r * 0.1);
  ctx.stroke();
  ctx.restore();
}

const TABLE_ROWS = [
  { branch: "Bogotá", sales: "$148.9M", delta: "+12,4%", positive: true, barVal: 148.9, lineVal: 162 },
  { branch: "Medellín", sales: "$248.2K", delta: "+12,4%", positive: true, barVal: 112.0, lineVal: 116 },
  { branch: "Cali", sales: "$148.2K", delta: "-4,9%", positive: false, barVal: 72.0, lineVal: 84 },
  { branch: "B/quilla", sales: "$64.9M", delta: "-4,9%", positive: false, barVal: 88.0, lineVal: 96 },
  { branch: "Cartagena", sales: "$668.2K", delta: "+12,4%", positive: true, barVal: 158.0, lineVal: 178 },
];

function drawChatWindow(ctx: CanvasRenderingContext2D, t: number, locale: Locale): void {
  const x = 98;
  const y = 248;
  const w = 738;
  const h = 748;

  ctx.save();
  // Ambient glass shadow
  ctx.shadowColor = "rgba(2, 6, 23, 0.72)";
  ctx.shadowBlur = 32;
  ctx.shadowOffsetY = 14;
  roundedRectPath(ctx, x, y, w, h, 18);
  const panelGrad = ctx.createLinearGradient(x, y, x, y + h);
  panelGrad.addColorStop(0, "rgba(18, 34, 62, 0.92)");
  panelGrad.addColorStop(1, "rgba(11, 22, 42, 0.95)");
  ctx.fillStyle = panelGrad;
  ctx.fill();
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;

  // Rim highlight on data return (Step 5 arrival ~9.4s..10.2s)
  const returnHit = t >= 9.3 && t <= 10.6 ? Math.sin(clamp01((t - 9.3) / 1.3) * Math.PI) : 0;
  ctx.lineWidth = 1.6 + returnHit * 1.4;
  ctx.strokeStyle =
    returnHit > 0.05
      ? `rgba(45, 212, 191, ${0.35 + returnHit * 0.55})`
      : "rgba(96, 165, 250, 0.28)";
  ctx.stroke();

  // Top title bar
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x, y + 54);
  ctx.lineTo(x + w, y + 54);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  ctx.stroke();

  // macOS window dots
  const dotColors = ["#ef4444", "#f59e0b", "#22c55e"];
  dotColors.forEach((c, idx) => {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(x + 28 + idx * 20, y + 27, 6.2, 0, Math.PI * 2);
    ctx.fill();
  });

  // Chat IA title
  drawBotAvatar(ctx, x + 106, y + 27, 13);
  ctx.fillStyle = "#f8fafc";
  ctx.font = '600 21px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(locale === "en" ? "AI Chat" : "Chat IA", x + 130, y + 28);
  ctx.restore();

  // --- STEP 1: Typing & User Question Bubble ---
  const promptText =
    locale === "en"
      ? "What were net sales by branch this quarter?"
      : "¿Cuáles fueron las ventas netas por sucursal este trimestre?";
  const typeProgress = rangeProgress(t, 0.3, 1.42);
  const enterPressed = t >= 1.45;
  const bubbleAppear = easeOutBack(rangeProgress(t, 1.45, 1.85));

  if (enterPressed) {
    const slideOffset = (1 - clamp01(rangeProgress(t, 1.45, 1.82))) * 56;
    const bubbleAlpha = clamp01(rangeProgress(t, 1.45, 1.7));
    ctx.save();
    ctx.globalAlpha = bubbleAlpha;
    ctx.translate(0, slideOffset);

    drawUserAvatar(ctx, x + 42, y + 114, 17);

    const bx = x + 74;
    const by = y + 84;
    const bw = 636;
    const bh = 62;
    const step1Pulse = t >= 1.45 && t <= 2.4 ? Math.sin(clamp01((t - 1.45) / 0.95) * Math.PI) : 0;
    ctx.shadowColor = `rgba(56, 189, 248, ${0.22 + step1Pulse * 0.45})`;
    ctx.shadowBlur = 14 + step1Pulse * 14;
    roundedRectPath(ctx, bx, by, bw, bh, 12);
    const bGrad = ctx.createLinearGradient(bx, by, bx + bw, by);
    bGrad.addColorStop(0, "rgba(30, 58, 108, 0.9)");
    bGrad.addColorStop(1, "rgba(23, 47, 89, 0.92)");
    ctx.fillStyle = bGrad;
    ctx.fill();
    ctx.lineWidth = 1.4 + step1Pulse * 0.9;
    ctx.strokeStyle = step1Pulse > 0.1 ? "#38bdf8" : "rgba(56, 189, 248, 0.42)";
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.fillStyle = "#f1f5f9";
    ctx.font = '500 18.5px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(promptText, bx + 20, by + bh / 2 + 1);

    // Floating label "1. Pregunta del usuario"
    const labelAlpha = clamp01(rangeProgress(t, 1.55, 1.9));
    drawNeonBadge(
      ctx,
      x + 412,
      y + 152,
      locale === "en" ? "1. User question" : "1. Pregunta del usuario",
      "#38bdf8",
      labelAlpha,
      0.85 + step1Pulse * 0.6,
    );
    ctx.restore();
    void bubbleAppear;
  }

  // --- STEP 3: Materialized SQL Box & Chat engine / SQL ---
  const sqlAppear = easeOutCubic(rangeProgress(t, 5.05, 5.55));
  if (sqlAppear > 0.01) {
    const sx = x + 236;
    const sy = y + 206;
    const sw = 474;
    const sh = 122;
    const engineActive =
      t >= 5.2 && t <= 6.8 ? 0.5 + 0.5 * Math.sin((t - 5.2) * Math.PI * 4) : 0;

    ctx.save();
    ctx.globalAlpha = sqlAppear;
    ctx.shadowColor = engineActive > 0 ? "rgba(192, 132, 252, 0.45)" : "rgba(56, 189, 248, 0.18)";
    ctx.shadowBlur = 14 + engineActive * 12;
    roundedRectPath(ctx, sx, sy, sw, sh, 12);
    ctx.fillStyle = "rgba(9, 19, 38, 0.94)";
    ctx.fill();
    ctx.lineWidth = 1.4 + engineActive * 0.8;
    ctx.strokeStyle =
      engineActive > 0.2 ? "rgba(192, 132, 252, 0.85)" : "rgba(96, 165, 250, 0.35)";
    ctx.stroke();

    ctx.shadowBlur = 0;
    const sqlLines = [
      "SELECT s.nombre, SUM(f.total_neto)",
      "AS ventas_netas FROM facturas f",
      "JOIN sucursales s ON s.id = f.sucursal_id",
      "GROUP BY s.nombre ORDER BY ventas_netas DESC;",
    ];
    ctx.font = '500 15.5px "JetBrains Mono Variable", ui-monospace, monospace';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const lineReveal = clamp01(rangeProgress(t, 5.1, 5.85));
    sqlLines.forEach((line, idx) => {
      const charCount = Math.floor(line.length * clamp01(lineReveal * 4 - idx * 0.65));
      if (charCount <= 0) return;
      ctx.fillStyle = idx === 0 ? "#e2e8f0" : "#cbd5e1";
      ctx.fillText(line.slice(0, charCount), sx + 20, sy + 24 + idx * 24);
    });

    // Label "Chat engine / SQL"
    drawNeonBadge(
      ctx,
      x + 448,
      y + 334,
      "Chat engine / SQL",
      engineActive > 0.2 ? "#38bdf8" : "#0ea5e9",
      clamp01(rangeProgress(t, 5.25, 5.7)),
      0.7 + engineActive * 0.8,
    );
    ctx.restore();
  }

  // --- STEP 6: Resultado en Chat: Tabla y Gráfico ---
  const resAppear = easeOutCubic(rangeProgress(t, 10.0, 10.55));
  if (resAppear > 0.01) {
    const rx = x + 74;
    const ry = y + 388;
    const rw = 636;
    const rh = 266;

    ctx.save();
    ctx.globalAlpha = resAppear;
    drawBotAvatar(ctx, x + 42, ry + 32, 17);

    const scale = 0.96 + 0.04 * resAppear;
    ctx.translate(rx + rw / 2, ry + rh / 2);
    ctx.scale(scale, scale);
    ctx.translate(-(rx + rw / 2), -(ry + rh / 2));

    ctx.shadowColor = "rgba(34, 211, 238, 0.16)";
    ctx.shadowBlur = 18;
    roundedRectPath(ctx, rx, ry, rw, rh, 12);
    ctx.fillStyle = "rgba(14, 28, 54, 0.94)";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "rgba(56, 189, 248, 0.36)";
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Header badge inside card: "6. Resultado en Chat: Tabla y Gráfico"
    roundedRectPath(ctx, rx + 14, ry + 11, 355, 30, 7);
    ctx.fillStyle = "rgba(15, 36, 68, 0.9)";
    ctx.fill();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.6)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    ctx.font = '600 15.5px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(
      locale === "en" ? "6. Chat Result: Table & Chart" : "6. Resultado en Chat: Tabla y Gráfico",
      rx + 26,
      ry + 26.5,
    );

    // Sub-panel Left: Data Table
    const tx = rx + 14;
    const ty = ry + 52;
    const tw = 294;
    const th = 200;
    roundedRectPath(ctx, tx, ty, tw, th, 9);
    ctx.fillStyle = "rgba(10, 21, 41, 0.85)";
    ctx.fill();
    ctx.strokeStyle = "rgba(71, 85, 105, 0.45)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Table header
    ctx.fillStyle = "rgba(30, 58, 108, 0.42)";
    ctx.fillRect(tx + 1, ty + 1, tw - 2, 30);
    ctx.fillStyle = "#e2e8f0";
    ctx.font = '600 12.5px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(locale === "en" ? "Branch" : "Sucursal", tx + 12, ty + 16);
    ctx.fillText(locale === "en" ? "Net Sales" : "Ventas Netas", tx + 102, ty + 16);
    ctx.fillText(locale === "en" ? "Var." : "Variación", tx + 210, ty + 16);

    TABLE_ROWS.forEach((row, idx) => {
      const rowAlpha = easeOutCubic(rangeProgress(t, 10.35 + idx * 0.28, 10.68 + idx * 0.28));
      if (rowAlpha <= 0.01) return;
      const rowY = ty + 32 + idx * 33;
      ctx.save();
      ctx.globalAlpha *= rowAlpha;
      if (idx > 0) {
        ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
        ctx.beginPath();
        ctx.moveTo(tx + 8, rowY);
        ctx.lineTo(tx + tw - 8, rowY);
        ctx.stroke();
      }
      ctx.fillStyle = "#e2e8f0";
      ctx.font = '500 13px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
      ctx.fillText(row.branch, tx + 12, rowY + 17);

      ctx.fillStyle = "#f8fafc";
      ctx.font = '500 13px "JetBrains Mono Variable", ui-monospace, monospace';
      ctx.fillText(row.sales, tx + 104, rowY + 17);

      // Percentage flash on arrival
      const flash =
        t >= 10.6 + idx * 0.28 && t <= 11.4 + idx * 0.28
          ? Math.sin(clamp01((t - (10.6 + idx * 0.28)) / 0.8) * Math.PI)
          : 0;
      const pctColor = row.positive ? "#34d399" : "#f87171";
      ctx.fillStyle = pctColor;
      if (flash > 0.1) {
        ctx.shadowColor = pctColor;
        ctx.shadowBlur = 10 * flash;
      }
      ctx.fillText(row.delta, tx + 212, rowY + 17);
      ctx.restore();
    });

    // Sub-panel Right: Bar + Trend Line Chart
    const cxBox = rx + 320;
    const cyBox = ry + 52;
    const cwBox = 302;
    const chBox = 200;
    roundedRectPath(ctx, cxBox, cyBox, cwBox, chBox, 9);
    ctx.fillStyle = "rgba(10, 21, 41, 0.85)";
    ctx.fill();
    ctx.strokeStyle = "rgba(71, 85, 105, 0.45)";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = "#f1f5f9";
    ctx.font = '600 13.5px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(
      locale === "en" ? "Net sales by branch" : "Ventas netas por sucursal",
      cxBox + 14,
      cyBox + 19,
    );

    const plotX = cxBox + 46;
    const plotY = cyBox + 38;
    const plotW = cwBox - 60;
    const plotH = chBox - 66;
    const maxVal = 195;

    // Y-axis ticks & dashed lines
    const yTicks = ["320M", "130K", "100M", "50K", "0"];
    ctx.font = '400 10px "JetBrains Mono Variable", ui-monospace, monospace';
    ctx.textAlign = "right";
    yTicks.forEach((lbl, idx) => {
      const ly = plotY + (plotH * idx) / (yTicks.length - 1);
      ctx.fillStyle = "#64748b";
      ctx.fillText(lbl, plotX - 6, ly + 1);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(plotX, ly);
      ctx.lineTo(plotX + plotW, ly);
      ctx.stroke();
      ctx.setLineDash([]);
    });

    // Bars with bounce spring animation
    const stepW = plotW / TABLE_ROWS.length;
    const barW = 24;
    const linePoints: Point[] = [];
    TABLE_ROWS.forEach((row, idx) => {
      const barCenterX = plotX + stepW * idx + stepW / 2;
      const targetH = (row.barVal / maxVal) * plotH;
      const bounce = easeOutBack(rangeProgress(t, 10.55 + idx * 0.13, 11.45 + idx * 0.13));
      const curH = Math.max(0, targetH * bounce);
      const barY = plotY + plotH - curH;

      const lineY = plotY + plotH - (row.lineVal / maxVal) * plotH;
      linePoints.push({ x: barCenterX, y: lineY });

      if (curH > 1) {
        const bGrad = ctx.createLinearGradient(0, barY, 0, plotY + plotH);
        bGrad.addColorStop(0, "#22d3ee");
        bGrad.addColorStop(1, "#2563eb");
        ctx.fillStyle = bGrad;
        roundedRectPath(ctx, barCenterX - barW / 2, barY, barW, curH, 3);
        ctx.fill();
      }

      // X-axis label
      ctx.fillStyle = "#94a3b8";
      ctx.font = '400 10px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
      ctx.textAlign = "center";
      ctx.fillText(row.branch, barCenterX, plotY + plotH + 15);
    });

    // Cyan trend line progressive draw
    const lineDraw = clamp01(rangeProgress(t, 11.35, 12.65));
    if (lineDraw > 0.01 && linePoints.length > 1) {
      const segs = buildRoundedPolylineSegments(linePoints, 2);
      ctx.save();
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2.4;
      ctx.shadowColor = "#22d3ee";
      ctx.shadowBlur = 12;
      strokePartialPolyline(ctx, segs.segments, segs.totalLength, lineDraw);

      // Glowing vertex points
      linePoints.forEach((pt, idx) => {
        const threshold = idx / (linePoints.length - 1);
        if (lineDraw >= threshold) {
          const pop = easeOutBack(clamp01((lineDraw - threshold) * 4));
          ctx.fillStyle = "#67e8f9";
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 4 * pop, 0, Math.PI * 2);
          ctx.fill();
        }
      });
      ctx.restore();
    }

    ctx.restore();
  }

  // --- Bottom Input Bar ---
  const ix = x + 22;
  const iy = y + h - 72;
  const iw = w - 44;
  const ih = 50;
  roundedRectPath(ctx, ix, iy, iw, ih, 10);
  ctx.fillStyle = "rgba(10, 20, 40, 0.92)";
  ctx.fill();
  ctx.lineWidth = 1.2;
  ctx.strokeStyle =
    typeProgress > 0 && !enterPressed
      ? "rgba(56, 189, 248, 0.65)"
      : "rgba(71, 85, 105, 0.5)";
  ctx.stroke();

  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = '400 17px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  const showCursor = !enterPressed && Math.sin(t * Math.PI * 3.5) > 0;
  if (!enterPressed && typeProgress > 0) {
    const typed = promptText.slice(0, Math.floor(promptText.length * typeProgress));
    ctx.fillStyle = "#f1f5f9";
    ctx.fillText(typed, ix + 18, iy + ih / 2 + 1);
    if (showCursor) {
      const tw = ctx.measureText(typed).width;
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(ix + 20 + tw, iy + 13, 2, 24);
    }
  } else {
    ctx.fillStyle = "#64748b";
    ctx.fillText("Type a message...", ix + 18, iy + ih / 2 + 1);
    if (showCursor) {
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(ix + 16, iy + 13, 2, 24);
    }
  }

  // Send icon on right of input bar
  const sendFlash = t >= 1.4 && t <= 1.75 ? Math.sin(clamp01((t - 1.4) / 0.35) * Math.PI) : 0;
  ctx.save();
  ctx.translate(ix + iw - 28, iy + ih / 2);
  ctx.fillStyle = sendFlash > 0.1 ? "#38bdf8" : "#64748b";
  if (sendFlash > 0.1) {
    ctx.shadowColor = "#38bdf8";
    ctx.shadowBlur = 14 * sendFlash;
  }
  ctx.beginPath();
  ctx.moveTo(-10, -8);
  ctx.lineTo(10, 0);
  ctx.lineTo(-10, 8);
  ctx.lineTo(-6, 0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();

  ctx.restore();
}

interface MiniTable {
  name: string;
  x: number;
  y: number;
  w: number;
  h: number;
  fields: { key?: "PK" | "FK"; col: string; type: string }[];
}

const ER_TABLES: MiniTable[] = [
  {
    name: "sucursales",
    x: 956,
    y: 122,
    w: 196,
    h: 112,
    fields: [
      { key: "PK", col: "id", type: "INT" },
      { col: "nombre", type: "TEXT" },
      { col: "ciudad", type: "TEXT" },
    ],
  },
  {
    name: "facturas",
    x: 1192,
    y: 122,
    w: 202,
    h: 132,
    fields: [
      { key: "PK", col: "id", type: "INT" },
      { key: "FK", col: "sucursal_id", type: "INT" },
      { key: "FK", col: "cliente_id", type: "INT" },
      { col: "total_neto", type: "NUMERIC" },
    ],
  },
  {
    name: "clientes",
    x: 956,
    y: 278,
    w: 196,
    h: 112,
    fields: [
      { key: "PK", col: "id", type: "INT" },
      { col: "segmento", type: "TEXT" },
      { col: "region", type: "TEXT" },
    ],
  },
  {
    name: "productos",
    x: 1192,
    y: 278,
    w: 202,
    h: 112,
    fields: [
      { key: "PK", col: "id", type: "INT" },
      { key: "FK", col: "factura_id", type: "INT" },
      { col: "categoria", type: "TEXT" },
    ],
  },
];

function drawErDiagramCard(ctx: CanvasRenderingContext2D, t: number, locale: Locale): void {
  const x = 934;
  const y = 62;
  const w = 484;
  const h = 362;

  const impactProgress = rangeProgress(t, 2.8, 4.1);
  const scanWave = rangeProgress(t, 2.85, 3.85);
  const erLit = t >= 2.85;
  const pulse = erLit ? 0.55 + 0.45 * Math.sin(t * 4.2) : 0;

  ctx.save();
  ctx.shadowColor = erLit ? `rgba(34, 211, 238, ${0.28 + pulse * 0.2})` : "rgba(2, 6, 23, 0.7)";
  ctx.shadowBlur = erLit ? 26 : 24;
  roundedRectPath(ctx, x, y, w, h, 16);
  const grad = ctx.createLinearGradient(x, y, x, y + h);
  grad.addColorStop(0, "rgba(18, 34, 62, 0.92)");
  grad.addColorStop(1, "rgba(11, 22, 42, 0.94)");
  ctx.fillStyle = grad;
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.lineWidth = erLit ? 1.8 : 1.3;
  ctx.strokeStyle = erLit ? `rgba(34, 211, 238, ${0.55 + pulse * 0.3})` : "rgba(96, 165, 250, 0.28)";
  ctx.stroke();

  // Header
  ctx.fillStyle = "#f8fafc";
  ctx.font = '600 20px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(
    locale === "en" ? "Entity-Relationship Diagram" : "Diagrama Entidad-Relación",
    x + w / 2,
    y + 29,
  );

  // Relationship connectors inside ER card
  ctx.save();
  const edgeGlow = erLit ? 0.6 + 0.4 * Math.sin(t * 5) : 0.2;
  ctx.strokeStyle = erLit ? `rgba(56, 189, 248, ${edgeGlow})` : "rgba(100, 116, 139, 0.5)";
  ctx.lineWidth = erLit ? 2 : 1.4;
  if (erLit) {
    ctx.shadowColor = "#22d3ee";
    ctx.shadowBlur = 8;
  }

  // sucursales -> facturas (1:N)
  ctx.beginPath();
  ctx.moveTo(1152, 162);
  ctx.lineTo(1192, 162);
  ctx.stroke();

  // sucursales -> clientes
  ctx.beginPath();
  ctx.moveTo(1054, 234);
  ctx.lineTo(1054, 278);
  ctx.stroke();

  // clientes -> facturas
  ctx.beginPath();
  ctx.moveTo(1152, 324);
  ctx.lineTo(1172, 324);
  ctx.lineTo(1172, 200);
  ctx.lineTo(1192, 200);
  ctx.stroke();

  // facturas -> productos (N:M)
  ctx.beginPath();
  ctx.moveTo(1293, 254);
  ctx.lineTo(1293, 278);
  ctx.stroke();

  ctx.shadowBlur = 0;
  ctx.fillStyle = erLit ? "#bae6fd" : "#94a3b8";
  ctx.font = '600 12px "JetBrains Mono Variable", ui-monospace, monospace';
  ctx.textAlign = "center";
  ctx.fillText("1:N", 1172, 148);
  ctx.fillText("N:M", 1316, 267);
  ctx.restore();

  // 4 Mini Tables
  ER_TABLES.forEach((tbl, idx) => {
    const tableBlink =
      erLit && t < 4.5
        ? 0.5 + 0.5 * Math.sin((t - 2.8) * 9 - idx * 0.9)
        : erLit
          ? 0.45 + 0.25 * Math.sin(t * 3 + idx)
          : 0;
    ctx.save();
    roundedRectPath(ctx, tbl.x, tbl.y, tbl.w, tbl.h, 8);
    ctx.fillStyle = "rgba(12, 25, 48, 0.95)";
    ctx.fill();
    ctx.lineWidth = erLit ? 1.4 : 1;
    ctx.strokeStyle = erLit
      ? `rgba(34, 211, 238, ${0.42 + tableBlink * 0.48})`
      : "rgba(100, 116, 139, 0.45)";
    if (erLit) {
      ctx.shadowColor = "rgba(34, 211, 238, 0.35)";
      ctx.shadowBlur = 10 + tableBlink * 8;
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Header divider
    ctx.fillStyle = "rgba(30, 58, 108, 0.5)";
    ctx.fillRect(tbl.x + 1, tbl.y + 1, tbl.w - 2, 24);
    ctx.fillStyle = "#f8fafc";
    ctx.font = '600 13px "JetBrains Mono Variable", ui-monospace, monospace';
    ctx.textAlign = "left";
    ctx.fillText(tbl.name, tbl.x + 10, tbl.y + 13);

    ctx.fillStyle = erLit ? "#67e8f9" : "#64748b";
    ctx.font = '500 11px "JetBrains Mono Variable", ui-monospace, monospace';
    ctx.textAlign = "right";
    ctx.fillText("TBL", tbl.x + tbl.w - 10, tbl.y + 13);

    tbl.fields.forEach((f, fIdx) => {
      const fy = tbl.y + 39 + fIdx * 20;
      ctx.textAlign = "left";
      if (f.key) {
        ctx.fillStyle = f.key === "PK" ? "#38bdf8" : "#22d3ee";
        ctx.font = '700 11px "JetBrains Mono Variable", ui-monospace, monospace';
        ctx.fillText(f.key, tbl.x + 10, fy);
      }
      ctx.fillStyle = "#cbd5e1";
      ctx.font = '400 11.5px "JetBrains Mono Variable", ui-monospace, monospace';
      ctx.fillText(f.col, tbl.x + (f.key ? 34 : 10), fy);

      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";
      ctx.fillText(f.type, tbl.x + tbl.w - 10, fy);
    });
    ctx.restore();
  });

  // Scan wave sweeping diagonally across the ER card during Step 2
  if (scanWave > 0 && scanWave < 1) {
    ctx.save();
    roundedRectPath(ctx, x, y, w, h, 16);
    ctx.clip();
    const waveX = x - 80 + (w + 160) * scanWave;
    const scanGrad = ctx.createLinearGradient(waveX - 70, y, waveX + 70, y);
    scanGrad.addColorStop(0, "rgba(34, 211, 238, 0)");
    scanGrad.addColorStop(0.5, "rgba(34, 211, 238, 0.34)");
    scanGrad.addColorStop(1, "rgba(34, 211, 238, 0)");
    ctx.fillStyle = scanGrad;
    ctx.fillRect(waveX - 70, y, 140, h);

    ctx.strokeStyle = "rgba(165, 243, 252, 0.85)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(waveX, y);
    ctx.lineTo(waveX, y + h);
    ctx.stroke();
    ctx.restore();
  }

  // Badge "2. Análisis de diagrama ER"
  const badgeAlpha = clamp01(impactProgress * 2.2);
  drawNeonBadge(
    ctx,
    x + w - 42,
    y + 126,
    locale === "en" ? "2. ER Diagram Analysis" : "2. Análisis de diagrama ER",
    "#22d3ee",
    badgeAlpha,
    0.8 + pulse * 0.5,
  );

  ctx.restore();
}

function drawServerRack3D(ctx: CanvasRenderingContext2D, t: number, locale: Locale): void {
  const cx = 1656;
  const cy = 626;
  const active = t >= 6.95;
  const intensity = active ? clamp01(rangeProgress(t, 6.95, 7.35)) : 0;
  const pulse = active ? 0.65 + 0.35 * Math.sin(t * 7.5) : 0;

  ctx.save();

  // Concentric processing rings on the floor beneath the server rack
  for (let i = 0; i < 3; i++) {
    const wavePhase = ((t * 0.75 + i * 0.33) % 1);
    const ringAlpha = active ? (1 - wavePhase) * 0.55 * intensity : 0.14;
    const rx = 88 + wavePhase * 120 * (active ? 1 : 0.35);
    const ry = 28 + wavePhase * 40 * (active ? 1 : 0.35);
    ctx.save();
    ctx.strokeStyle = `rgba(34, 211, 238, ${ringAlpha})`;
    ctx.lineWidth = active ? 2 : 1.2;
    ctx.beginPath();
    ctx.ellipse(cx, cy + 92, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  // Lateral circuit traces radiating from the 3D rack
  const traceOffsets = [-42, -16, 10, 36];
  traceOffsets.forEach((dy, idx) => {
    const traceAlpha = active ? 0.4 + 0.5 * Math.sin(t * 8 + idx) : 0.22;
    ctx.strokeStyle = `rgba(56, 189, 248, ${traceAlpha})`;
    ctx.lineWidth = 1.6;
    // Left traces
    ctx.beginPath();
    ctx.moveTo(cx - 72, cy + dy);
    ctx.lineTo(cx - 145 - (idx % 2) * 28, cy + dy);
    ctx.stroke();
    // Right traces
    ctx.beginPath();
    ctx.moveTo(cx + 72, cy + dy);
    ctx.lineTo(cx + 145 + (idx % 2) * 28, cy + dy);
    ctx.stroke();

    if (active) {
      const dotU = (t * 1.4 + idx * 0.27) % 1;
      ctx.fillStyle = "#67e8f9";
      ctx.beginPath();
      ctx.arc(cx - 72 - dotU * 85, cy + dy, 2.5, 0, Math.PI * 2);
      ctx.arc(cx + 72 + dotU * 85, cy + dy, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  // Isometric 3D server chassis
  const topY = cy - 95;
  const midY = cy - 60;
  const botY = cy + 80;
  const halfW = 68;
  const depthY = 30;

  ctx.shadowColor = active ? `rgba(34, 211, 238, ${0.45 + pulse * 0.35})` : "rgba(14, 165, 233, 0.2)";
  ctx.shadowBlur = active ? 32 : 14;

  // Top diamond face
  ctx.beginPath();
  ctx.moveTo(cx, topY);
  ctx.lineTo(cx + halfW, midY);
  ctx.lineTo(cx, midY + depthY);
  ctx.lineTo(cx - halfW, midY);
  ctx.closePath();
  ctx.fillStyle = "#163561";
  ctx.fill();
  ctx.lineWidth = 1.8;
  ctx.strokeStyle = active ? "#67e8f9" : "#38bdf8";
  ctx.stroke();

  // Left isometric face (front-left with server blades)
  ctx.beginPath();
  ctx.moveTo(cx - halfW, midY);
  ctx.lineTo(cx, midY + depthY);
  ctx.lineTo(cx, botY + depthY);
  ctx.lineTo(cx - halfW, botY);
  ctx.closePath();
  const leftGrad = ctx.createLinearGradient(cx - halfW, midY, cx, botY);
  leftGrad.addColorStop(0, "#10284d");
  leftGrad.addColorStop(1, "#0b1a36");
  ctx.fillStyle = leftGrad;
  ctx.fill();
  ctx.strokeStyle = active ? "#38bdf8" : "rgba(56, 189, 248, 0.65)";
  ctx.stroke();

  // Right isometric face
  ctx.beginPath();
  ctx.moveTo(cx, midY + depthY);
  ctx.lineTo(cx + halfW, midY);
  ctx.lineTo(cx + halfW, botY);
  ctx.lineTo(cx, botY + depthY);
  ctx.closePath();
  const rightGrad = ctx.createLinearGradient(cx, midY, cx + halfW, botY);
  rightGrad.addColorStop(0, "#0b1c3a");
  rightGrad.addColorStop(1, "#071226");
  ctx.fillStyle = rightGrad;
  ctx.fill();
  ctx.strokeStyle = active ? "#22d3ee" : "rgba(56, 189, 248, 0.45)";
  ctx.stroke();
  ctx.shadowBlur = 0;

  // 3 stacked server blade modules on left & right faces with blinking LEDs
  for (let b = 0; b < 3; b++) {
    const by = midY + 18 + b * 40;
    // Left blade slot
    ctx.beginPath();
    ctx.moveTo(cx - halfW + 8, by);
    ctx.lineTo(cx - 8, by + 23);
    ctx.lineTo(cx - 8, by + 46);
    ctx.lineTo(cx - halfW + 8, by + 23);
    ctx.closePath();
    ctx.fillStyle = "rgba(8, 17, 34, 0.9)";
    ctx.fill();
    ctx.strokeStyle = active ? "rgba(56, 189, 248, 0.7)" : "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 1;
    ctx.stroke();

    // Blinking drive LEDs on each blade
    const ledBlink = active ? 0.45 + 0.55 * Math.sin(t * 14 + b * 2.1) : 0.28;
    const ledColor = b % 2 === 0 ? `rgba(52, 211, 153, ${ledBlink})` : `rgba(34, 211, 238, ${ledBlink})`;
    ctx.fillStyle = ledColor;
    ctx.beginPath();
    ctx.arc(cx - halfW + 17, by + 17, 3.2, 0, Math.PI * 2);
    ctx.arc(cx - halfW + 28, by + 22, 2.5, 0, Math.PI * 2);
    ctx.fill();

    // Glowing horizontal slot bar
    ctx.strokeStyle = active ? `rgba(103, 232, 249, ${0.5 + ledBlink * 0.4})` : "rgba(56, 189, 248, 0.3)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 32, by + 22);
    ctx.lineTo(cx - 13, by + 31);
    ctx.stroke();

    // Right side vent stripes
    ctx.strokeStyle = active ? "rgba(34, 211, 238, 0.45)" : "rgba(56, 189, 248, 0.22)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(cx + 10, by + 25);
    ctx.lineTo(cx + halfW - 10, by + 2);
    ctx.stroke();
  }

  // Badge "4. Servidor DB" above rack
  drawNeonBadge(
    ctx,
    cx,
    458,
    locale === "en" ? "4. DB Server" : "4. Servidor DB",
    "#38bdf8",
    active ? 1 : 0.42,
    active ? 0.9 + pulse * 0.5 : 0.25,
    "center",
  );

  // Caption below rack
  ctx.fillStyle = "#f8fafc";
  ctx.font = '600 22px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(
    locale === "en" ? "Database Server" : "Servidor de Base de Datos",
    cx,
    798,
  );
  ctx.fillStyle = "#94a3b8";
  ctx.font = '400 18px "Inter Variable", ui-sans-serif, system-ui, sans-serif';
  ctx.fillText("(PostgreSQL / SQL Server)", cx, 830);

  ctx.restore();
}

function drawEnergyFlow(
  ctx: CanvasRenderingContext2D,
  points: Point[],
  radius: number,
  colorStart: string,
  colorEnd: string,
  drawProgress: number,
  pulsePhase: number,
  arrowSize = 20,
): { segments: PolySegment[]; totalLength: number } {
  const { segments, totalLength } = buildRoundedPolylineSegments(points, radius);
  if (drawProgress <= 0.01) return { segments, totalLength };

  ctx.save();
  const first = points[0];
  const last = points[points.length - 1];
  const grad = ctx.createLinearGradient(first.x, first.y, last.x, last.y);
  grad.addColorStop(0, colorStart);
  grad.addColorStop(1, colorEnd);

  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Soft outer glow
  ctx.strokeStyle = grad;
  ctx.lineWidth = 10;
  ctx.globalAlpha = 0.22;
  ctx.shadowColor = colorEnd;
  ctx.shadowBlur = 22;
  strokePartialPolyline(ctx, segments, totalLength, drawProgress);

  // Bright core beam
  ctx.globalAlpha = 0.95;
  ctx.lineWidth = 4.2;
  ctx.shadowBlur = 14;
  const tip = strokePartialPolyline(ctx, segments, totalLength, drawProgress);

  // Traveling energy packet along active line after drawn
  if (drawProgress >= 0.98) {
    const packet = samplePolylineAt(segments, totalLength, pulsePhase % 1);
    ctx.fillStyle = "#ffffff";
    ctx.shadowColor = colorEnd;
    ctx.shadowBlur = 18;
    ctx.beginPath();
    ctx.arc(packet.x, packet.y, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }

  drawArrowHead(ctx, tip.x, tip.y, tip.angle, arrowSize, colorEnd, clamp01(drawProgress * 3));
  ctx.restore();
  return { segments, totalLength };
}

export function renderMotionInfographic(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  timeSec: number,
  options: RenderOptions = {},
): void {
  const cycleT =
    ((timeSec % INFOGRAPHIC_CYCLE_SEC) + INFOGRAPHIC_CYCLE_SEC) % INFOGRAPHIC_CYCLE_SEC;
  const isResting = cycleT >= INFOGRAPHIC_DURATION_SEC;
  // During the 10s rest window, hold all step animations steadily at their completed state (13.99s)
  const t = isResting ? INFOGRAPHIC_DURATION_SEC - 0.01 : cycleT;
  const locale = options.locale ?? "es";
  const dynamicCamera = options.dynamicCamera ?? false;

  ctx.save();
  ctx.clearRect(0, 0, width, height);

  // Normalize to 1920x1080 virtual canvas
  ctx.scale(width / INFOGRAPHIC_WIDTH, height / INFOGRAPHIC_HEIGHT);

  // Keep viewport steady by default so only the infographic elements animate
  if (dynamicCamera) {
    const cam = sampleCamera(t);
    ctx.translate(INFOGRAPHIC_WIDTH / 2, INFOGRAPHIC_HEIGHT / 2);
    ctx.scale(cam.zoom, cam.zoom);
    ctx.translate(-cam.fx, -cam.fy);
  }

  // 1. Background tech grid & drifting particles
  drawBackground(ctx, isResting ? INFOGRAPHIC_DURATION_SEC : t);

  // 2. Main Glassmorphic Modules
  drawChatWindow(ctx, t, locale);
  drawErDiagramCard(ctx, t, locale);
  drawServerRack3D(ctx, t, locale);

  // 3. Step 2: Cyan Flow ("1. Consulta esquema") — Chat Bubble -> ER Diagram
  const step2Flow = easeInOutCubic(rangeProgress(t, 2.0, 2.95));
  drawEnergyFlow(
    ctx,
    [
      { x: 465, y: 330 },
      { x: 465, y: 162 },
      { x: 926, y: 162 },
    ],
    28,
    "#38bdf8",
    "#22d3ee",
    step2Flow,
    isResting ? 0.5 : t * 0.55,
  );
  drawNeonBadge(
    ctx,
    546,
    98,
    locale === "en" ? "1. Schema lookup" : "1. Consulta esquema",
    "#22d3ee",
    clamp01(rangeProgress(t, 2.05, 2.45)),
    t >= 2.0 && t <= 4.0 ? 1.15 : 0.7,
  );

  // 4. Step 3: Purple Flow ("3. Retorno de SQL") — ER Diagram -> Chat SQL Box
  const step3Flow = easeInOutCubic(rangeProgress(t, 4.0, 5.05));
  const step3Segs = drawEnergyFlow(
    ctx,
    [
      { x: 1156, y: 424 },
      { x: 1156, y: 506 },
      { x: 816, y: 506 },
    ],
    24,
    "#a855f7",
    "#c084fc",
    step3Flow,
    isResting ? 0.5 : t * 0.65 + 0.3,
  );
  drawNeonBadge(
    ctx,
    888,
    444,
    locale === "en" ? "3. SQL Return" : "3. Retorno de SQL",
    "#c084fc",
    clamp01(rangeProgress(t, 4.05, 4.45)),
    t >= 4.0 && t <= 6.0 ? 1.15 : 0.7,
  );
  // Dragging floating SQL code particle along Step 3 arrow
  if (!isResting && t >= 4.1 && t <= 6.0) {
    const codeU = clamp01(rangeProgress(t, 4.1, 5.25));
    const pt = samplePolylineAt(step3Segs.segments, step3Segs.totalLength, codeU);
    ctx.save();
    ctx.globalAlpha = Math.sin(clamp01(rangeProgress(t, 4.1, 5.5)) * Math.PI);
    ctx.fillStyle = "#e9d5ff";
    ctx.shadowColor = "#a855f7";
    ctx.shadowBlur = 10;
    ctx.font = '500 14px "JetBrains Mono Variable", ui-monospace, monospace';
    ctx.fillText("SELECT s.nombre, SUM(f.total_neto)", Math.min(pt.x + 12, 910), pt.y + 34);
    ctx.restore();
  }

  // 5. Step 4: Gold/Orange Horizontal Flow ("4. Ejecuta SQL en Servidor") — Chat SQL -> Server Rack
  const step4Flow = easeInOutCubic(rangeProgress(t, 6.0, 7.05));
  drawEnergyFlow(
    ctx,
    [
      { x: 814, y: 558 },
      { x: 938, y: 558 },
      { x: 974, y: 596 },
      { x: 1492, y: 596 },
    ],
    18,
    "#f59e0b",
    "#38bdf8",
    step4Flow,
    isResting ? 0.5 : t * 0.75 + 0.1,
  );
  drawNeonBadge(
    ctx,
    1060,
    628,
    locale === "en" ? "4. Execute SQL on Server" : "4. Ejecuta SQL en Servidor",
    "#f59e0b",
    clamp01(rangeProgress(t, 6.1, 6.55)),
    t >= 6.0 && t <= 8.0 ? 1.15 : 0.7,
  );

  // 6. Step 5: Aqua-Green Curved Return Flow ("5. Retorno de datos") — Server Rack -> Chat Results
  const step5Flow = easeInOutCubic(rangeProgress(t, 8.0, 9.4));
  const step5Segs = drawEnergyFlow(
    ctx,
    [
      { x: 1656, y: 746 },
      { x: 1656, y: 856 },
      { x: 952, y: 856 },
      { x: 952, y: 778 },
      { x: 842, y: 778 },
    ],
    26,
    "#38bdf8",
    "#2dd4bf",
    step5Flow,
    isResting ? 0.5 : t * 0.65 + 0.4,
  );
  drawNeonBadge(
    ctx,
    1122,
    894,
    locale === "en" ? "5. Data Return" : "5. Retorno de datos",
    "#2dd4bf",
    clamp01(rangeProgress(t, 8.1, 8.55)),
    t >= 8.0 && t <= 10.0 ? 1.15 : 0.7,
  );

  // Moving data particles along Step 5 return stream during active phase
  if (!isResting && t >= 8.15) {
    const tokens = ["Bogotá $148.9M", "6,000 rows", "+12,4%", "SUM(total_neto)"];
    tokens.forEach((tok, idx) => {
      const streamU = ((t - 8.15) * 0.42 + idx * 0.24) % 1;
      const alpha = t < 9.5 ? clamp01(rangeProgress(t, 8.15, 8.6)) : 0.55;
      const pt = samplePolylineAt(step5Segs.segments, step5Segs.totalLength, streamU);
      ctx.save();
      ctx.globalAlpha = alpha * Math.sin(streamU * Math.PI);
      ctx.fillStyle = idx % 2 === 0 ? "#a7f3d0" : "#67e8f9";
      ctx.font = '500 13.5px "JetBrains Mono Variable", ui-monospace, monospace';
      ctx.shadowColor = "#2dd4bf";
      ctx.shadowBlur = 8;
      ctx.fillText(tok, pt.x - 42, pt.y - 20);
      ctx.restore();
    });
  }

  ctx.restore();
}
