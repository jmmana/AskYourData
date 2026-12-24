import { headerHeight, ROW_HEIGHT } from "@/components/schema-diagram/cardSize";

interface ExportableColumn {
  name: string;
  type?: string | null;
  role?: string;
  description?: string | null;
  isPk: boolean;
  isFk: boolean;
  isLinked: boolean;
}

export interface ExportableNode {
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  description?: string | null;
  /** Las columnas a la vista; `totalColumns` cuenta también las recogidas. */
  columns: ExportableColumn[];
  totalColumns: number;
  accentColor: string;
}

export interface ExportableEdge {
  /** Trazado SVG de la línea, tal como se ve en pantalla. */
  path: string;
  source: { x: number; y: number };
  /** `angle`: hacia dónde apunta la flecha, en radianes. */
  target: { x: number; y: number; angle: number };
  sourceColor: string;
  targetColor: string;
  labelText: string;
  labelAt: { x: number; y: number };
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

export async function exportDiagramAsPng(params: {
  nodes: ExportableNode[];
  edges: ExportableEdge[];
  isDark: boolean;
  filename?: string;
}): Promise<boolean> {
  const { nodes, edges, isDark, filename = "esquema-er.png" } = params;
  if (typeof document === "undefined" || nodes.length === 0) return false;

  const pad = 64;
  // La etiqueta de una tabla que se une a sí misma queda por fuera de todas las tarjetas.
  const halfLabel = (edge: ExportableEdge) => edge.labelText.length * 3.5 + 14;
  const left = edges.map((edge) => edge.labelAt.x - halfLabel(edge));
  const right = edges.map((edge) => edge.labelAt.x + halfLabel(edge));
  const minX = Math.min(...nodes.map((n) => n.x), ...left) - pad;
  const minY = Math.min(...nodes.map((n) => n.y)) - pad;
  const maxX = Math.max(...nodes.map((n) => n.x + n.width), ...right) + pad;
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

  // Conexiones de dos colores (origen -> destino)
  for (const edge of edges) {
    const grad = ctx.createLinearGradient(
      edge.source.x,
      edge.source.y,
      edge.target.x,
      edge.target.y,
    );
    grad.addColorStop(0, edge.sourceColor);
    grad.addColorStop(0.48, edge.sourceColor);
    grad.addColorStop(0.52, edge.targetColor);
    grad.addColorStop(1, edge.targetColor);

    ctx.save();
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.4;
    ctx.setLineDash([8, 4]);
    ctx.stroke(new Path2D(edge.path));
    ctx.restore();

    // Flecha en el extremo destino
    const arrowLen = 9;
    ctx.save();
    ctx.translate(edge.target.x, edge.target.y);
    ctx.rotate(edge.target.angle);
    ctx.fillStyle = edge.targetColor;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(-arrowLen, -4.5);
    ctx.lineTo(-arrowLen, 4.5);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Tarjetas de tablas
  for (const node of nodes) {
    const headerH = headerHeight(Boolean(node.description));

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
    ctx.fillText(node.name, node.x + 28, node.y + 22);

    ctx.fillStyle = isDark ? "#94A3B8" : "#64748B";
    ctx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "right";
    ctx.fillText(`${node.totalColumns} col`, node.x + node.width - 12, node.y + 22);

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
    node.columns.forEach((col, idx) => {
      const cy = node.y + headerH + idx * ROW_HEIGHT;
      if (col.isLinked) {
        ctx.fillStyle = isDark ? `${node.accentColor}16` : `${node.accentColor}0D`;
        ctx.fillRect(node.x, cy, node.width, ROW_HEIGHT);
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
  for (const { labelText, labelAt, sourceColor, targetColor } of edges) {
    if (!labelText) continue;
    ctx.save();
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, monospace";
    const textW = ctx.measureText(labelText).width;
    const boxW = textW + 28;
    const boxH = 20;
    drawRoundedRect(ctx, labelAt.x - boxW / 2, labelAt.y - boxH / 2, boxW, boxH, 6);
    ctx.fillStyle = isDark ? "#0F172A" : "#FFFFFF";
    ctx.fill();
    ctx.strokeStyle = isDark ? "#334155" : "#E2E8F0";
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = sourceColor;
    ctx.beginPath();
    ctx.arc(labelAt.x - boxW / 2 + 8, labelAt.y, 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = isDark ? "#E2E8F0" : "#334155";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(labelText, labelAt.x, labelAt.y + 0.5);

    ctx.fillStyle = targetColor;
    ctx.beginPath();
    ctx.arc(labelAt.x + boxW / 2 - 8, labelAt.y, 3, 0, Math.PI * 2);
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
