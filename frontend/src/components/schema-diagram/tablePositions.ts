import type { SemanticRelationshipSummary, SemanticTableSummary } from "@/features/chat/api";
import { DIAGRAM_NODE_WIDTH, estimateDiagramNodeHeight } from "@/lib/diagramExport";
import type { LayoutMode } from "@/lib/diagramLayout";

export function parseRef(ref: string): { table: string; column: string } {
  const dot = ref.indexOf(".");
  if (dot === -1) return { table: ref.trim(), column: "" };
  return {
    table: ref.slice(0, dot).trim(),
    column: ref.slice(dot + 1).trim(),
  };
}

export function computePositions(
  tables: SemanticTableSummary[],
  relationships: SemanticRelationshipSummary[],
  mode: LayoutMode,
): Map<string, { x: number; y: number }> {
  const positions = new Map<string, { x: number; y: number }>();
  if (tables.length === 0) return positions;

  if (mode === "grid") {
    const cols = tables.length <= 2 ? tables.length : tables.length <= 6 ? 3 : 4;
    const xGap = DIAGRAM_NODE_WIDTH + 96;
    const rowHeights: number[] = [];

    tables.forEach((tbl, idx) => {
      const row = Math.floor(idx / cols);
      const h = estimateDiagramNodeHeight((tbl.columns ?? []).length, Boolean(tbl.description));
      rowHeights[row] = Math.max(rowHeights[row] ?? 0, h);
    });

    const rowY: number[] = [40];
    for (let r = 1; r < rowHeights.length; r++) {
      rowY[r] = rowY[r - 1]! + rowHeights[r - 1]! + 48;
    }

    tables.forEach((tbl, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      positions.set(tbl.name, { x: 40 + col * xGap, y: rowY[row]! });
    });
    return positions;
  }

  // Flujo horizontal basado en dirección FK: origen (izquierda) -> centro -> dimensiones (derecha)
  const outDegree = new Map<string, number>();
  const inDegree = new Map<string, number>();
  for (const t of tables) {
    outDegree.set(t.name, 0);
    inDegree.set(t.name, 0);
  }
  for (const rel of relationships) {
    const from = parseRef(rel.from).table;
    const to = parseRef(rel.to).table;
    if (from && to && from !== to) {
      outDegree.set(from, (outDegree.get(from) ?? 0) + 1);
      inDegree.set(to, (inDegree.get(to) ?? 0) + 1);
    }
  }

  const leftTier: SemanticTableSummary[] = [];
  const centerTier: SemanticTableSummary[] = [];
  const rightTier: SemanticTableSummary[] = [];

  for (const t of tables) {
    const out = outDegree.get(t.name) ?? 0;
    const inc = inDegree.get(t.name) ?? 0;
    if (out > 0 && inc === 0) {
      leftTier.push(t);
    } else if (out > 0 && inc > 0) {
      centerTier.push(t);
    } else {
      rightTier.push(t);
    }
  }

  const tiers = [leftTier, centerTier, rightTier].filter((tier) => tier.length > 0);
  const xStep = DIAGRAM_NODE_WIDTH + 165;
  const maxHeight = Math.max(
    ...tiers.map((tier) =>
      tier.reduce(
        (acc, t, idx) =>
          acc +
          estimateDiagramNodeHeight((t.columns ?? []).length, Boolean(t.description)) +
          (idx > 0 ? 40 : 0),
        0,
      ),
    ),
    360,
  );

  tiers.forEach((tier, tierIdx) => {
    const tierTotalHeight = tier.reduce(
      (acc, t, idx) =>
        acc +
        estimateDiagramNodeHeight((t.columns ?? []).length, Boolean(t.description)) +
        (idx > 0 ? 40 : 0),
      0,
    );
    let y = 40 + Math.max(0, Math.round((maxHeight - tierTotalHeight) / 2));
    const x = 40 + tierIdx * xStep;

    for (const t of tier) {
      positions.set(t.name, { x, y });
      y += estimateDiagramNodeHeight((t.columns ?? []).length, Boolean(t.description)) + 40;
    }
  });

  return positions;
}
