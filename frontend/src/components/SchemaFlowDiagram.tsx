import "@xyflow/react/dist/style.css";
import {
  Background,
  BackgroundVariant,
  Controls,
  EdgeLabelRenderer,
  getSmoothStepPath,
  Handle,
  MarkerType,
  MiniMap,
  Panel,
  Position,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  type OnNodeDrag,
  type OnNodesChange,
} from "@xyflow/react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Check,
  Database,
  Download,
  EyeOff,
  KeyRound,
  LayoutGrid,
  Link2,
  Map as MapIcon,
  Maximize2,
  MessageSquare,
  MessageSquareText,
  Move,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Table2,
  Workflow,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import type {
  SaveTableAnnotationsInput,
  SemanticRelationshipSummary,
  SemanticTableSummary,
} from "@/features/chat/api";
import {
  applyEdgeEndpointSlotOffset,
  buildCustomWaypointEdgePath,
  DIAGRAM_MAX_COLLAPSED_COLUMNS,
  DIAGRAM_NODE_WIDTH,
  estimateDiagramNodeHeight,
  exportDiagramAsPng,
  projectPointToNodePerimeter,
  resolveAutoEdgeSides,
  resolveClearEdgeLabelPosition,
  resolveHandleAnchorPoint,
  resolvePerimeterAnchorPoint,
  type DiagramNodeRect,
  type ExportableEdge,
  type ExportableNode,
} from "@/lib/diagramExport";
import { useI18n } from "@/lib/i18n";
import {
  findTableColorConflicts,
  resolveTableThemeMap,
  SCHEMA_TABLE_PALETTE,
  type SchemaTableColorTheme,
} from "@/lib/schemaColors";
import { useTheme } from "@/lib/theme";

type LayoutMode = "flow" | "grid";
type EdgeSide = "top" | "bottom" | "left" | "right";
type EdgeSideChoice = EdgeSide | "auto";

interface EdgeSidePreference {
  sourceSide?: EdgeSide;
  targetSide?: EdgeSide;
  sourceRatio?: number;
  targetRatio?: number;
}

const DIAGRAM_LAYOUT_STORAGE_PREFIX = "askyourdata.diagramLayout.";

interface StoredDiagramLayout {
  layoutMode?: LayoutMode;
  positions?: Record<string, { x: number; y: number }>;
  edgeSides?: Record<string, EdgeSidePreference>;
  edgeWaypoints?: Record<string, { x: number; y: number }>;
}

function isValidEdgeSide(value: unknown): value is EdgeSide {
  return value === "top" || value === "bottom" || value === "left" || value === "right";
}

function makeRelationKey(rel: SemanticRelationshipSummary): string {
  return `${rel.from.trim()}->${rel.to.trim()}`;
}

function resolveDiagramStorageKey(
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

function readStoredLayout(key: string): StoredDiagramLayout | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object") return null;
    const obj = parsed as Record<string, unknown>;
    const layoutMode =
      obj.layoutMode === "flow" || obj.layoutMode === "grid" ? obj.layoutMode : undefined;
    const positions: Record<string, { x: number; y: number }> = {};
    if (obj.positions && typeof obj.positions === "object") {
      for (const [name, coord] of Object.entries(obj.positions as Record<string, unknown>)) {
        if (
          coord &&
          typeof coord === "object" &&
          typeof (coord as { x?: unknown }).x === "number" &&
          Number.isFinite((coord as { x: number }).x) &&
          typeof (coord as { y?: unknown }).y === "number" &&
          Number.isFinite((coord as { y: number }).y)
        ) {
          positions[name] = {
            x: Math.round((coord as { x: number }).x),
            y: Math.round((coord as { y: number }).y),
          };
        }
      }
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
    const edgeWaypoints: Record<string, { x: number; y: number }> = {};
    if (obj.edgeWaypoints && typeof obj.edgeWaypoints === "object") {
      for (const [relKey, coord] of Object.entries(
        obj.edgeWaypoints as Record<string, unknown>,
      )) {
        if (
          coord &&
          typeof coord === "object" &&
          typeof (coord as { x?: unknown }).x === "number" &&
          Number.isFinite((coord as { x: number }).x) &&
          typeof (coord as { y?: unknown }).y === "number" &&
          Number.isFinite((coord as { y: number }).y)
        ) {
          edgeWaypoints[relKey] = {
            x: Math.round((coord as { x: number }).x),
            y: Math.round((coord as { y: number }).y),
          };
        }
      }
    }
    return { layoutMode, positions, edgeSides, edgeWaypoints };
  } catch {
    return null;
  }
}

function writeStoredLayout(key: string, payload: StoredDiagramLayout): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(key, JSON.stringify(payload));
  } catch {
    // Ignorar errores de cuota o modo privado.
  }
}

interface TableColumnItem {
  name: string;
  type?: string | null;
  role?: string;
  description?: string | null;
  hidden?: boolean;
  isPk: boolean;
  isFk: boolean;
  isLinked: boolean;
}

interface SchemaNodeData extends Record<string, unknown> {
  tableName: string;
  description?: string | null;
  columns: TableColumnItem[];
  totalColumns: number;
  accent: SchemaTableColorTheme;
  accentColor: string;
  dimmed: boolean;
  highlighted: boolean;
  selectedColumn?: string | null;
  onSelectColumn?: (tableName: string, columnName: string) => void;
  hasCommentLabel: (column: string) => string;
  noCommentLabel: (column: string) => string;
  noCommentTitle: string;
  showMoreLabel: (count: number) => string;
  showLessLabel: string;
}

interface SchemaEdgeData extends Record<string, unknown> {
  relKey: string;
  sourceColor: string;
  targetColor: string;
  labelText?: string;
  dragHandleLabel?: string;
  dragSourceLabel?: string;
  dragTargetLabel?: string;
  sourceSide?: EdgeSide;
  targetSide?: EdgeSide;
  sourceRatio?: number | null;
  targetRatio?: number | null;
  sourceSlotOffset?: number;
  targetSlotOffset?: number;
  sourceRect?: DiagramNodeRect;
  targetRect?: DiagramNodeRect;
  waypoint?: { x: number; y: number } | null;
  animatedFlow: boolean;
  isRelated: boolean;
  isSelected: boolean;
  dimmed: boolean;
  isDark: boolean;
  edgeIndex: number;
  nodeRects?: DiagramNodeRect[];
  onSelectEdge?: (edgeId: string) => void;
  onMoveEdge?: (
    edgeId: string,
    relKey: string,
    point: { x: number; y: number },
    commit: boolean,
  ) => void;
  onMoveEdgeEndpoint?: (
    edgeId: string,
    relKey: string,
    end: "source" | "target",
    side: EdgeSide,
    ratio: number,
    commit: boolean,
  ) => void;
}

type SchemaFlowNode = Node<SchemaNodeData, "schemaTable">;
type SchemaFlowEdge = Edge<SchemaEdgeData, "schemaFlow">;

function parseRef(ref: string): { table: string; column: string } {
  const dot = ref.indexOf(".");
  if (dot === -1) return { table: ref.trim(), column: "" };
  return {
    table: ref.slice(0, dot).trim(),
    column: ref.slice(dot + 1).trim(),
  };
}

function computePositions(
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

function SchemaTableNode({ data, selected }: NodeProps<SchemaFlowNode>) {
  const [expanded, setExpanded] = useState(false);
  const visibleColumns = expanded
    ? data.columns
    : data.columns.slice(0, DIAGRAM_MAX_COLLAPSED_COLUMNS);
  const hiddenCount = Math.max(0, data.columns.length - DIAGRAM_MAX_COLLAPSED_COLUMNS);
  const { accent, accentColor } = data;

  return (
    <div
      style={{ width: DIAGRAM_NODE_WIDTH }}
      className={`overflow-hidden rounded-xl border bg-card text-card-foreground shadow-sm transition-all ${
        selected || data.highlighted ? `ring-2 ${accent.ring}` : accent.border
      } ${data.dimmed ? "opacity-35" : "opacity-100"}`}
    >
      {/* Puertos en los 4 lados de la tabla (arriba, abajo, izquierda y derecha) */}
      <Handle
        type="target"
        position={Position.Top}
        id="target:top:__table__"
        style={{ left: "44%" }}
        className="!-top-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="source"
        position={Position.Top}
        id="source:top:__table__"
        style={{ left: "56%" }}
        className="!-top-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="target"
        position={Position.Bottom}
        id="target:bottom:__table__"
        style={{ left: "44%" }}
        className="!-bottom-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="source"
        position={Position.Bottom}
        id="source:bottom:__table__"
        style={{ left: "56%" }}
        className="!-bottom-1 !size-2 !border-2 !border-card !bg-slate-300 dark:!bg-slate-600"
      />
      <Handle
        type="target"
        position={Position.Left}
        id="target:left:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="source"
        position={Position.Left}
        id="source:left:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="target"
        position={Position.Right}
        id="target:right:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />
      <Handle
        type="source"
        position={Position.Right}
        id="source:right:__table__"
        style={{ backgroundColor: accentColor }}
        className="!top-5 !size-2.5 !border-2 !border-background !opacity-0"
      />

      {/* Cabecera con color único y de alto contraste por tabla */}
      <div className={`border-b border-border/70 px-3 py-2 ${accent.headerBg}`}>
        <div className="flex items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className="inline-block size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: accentColor }}
              aria-hidden
            />
            <Table2 className={`size-3.5 shrink-0 ${accent.iconText}`} aria-hidden />
            <span className="truncate font-mono text-xs font-semibold text-foreground">
              {data.tableName}
            </span>
          </div>
          <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
            {data.totalColumns} col
          </span>
        </div>
        {data.description && (
          <p
            title={data.description}
            className="mt-1 line-clamp-1 text-[11px] text-muted-foreground"
          >
            {data.description}
          </p>
        )}
      </div>

      {/* Columnas */}
      <div className="divide-y divide-border/50 bg-card">
        {visibleColumns.map((col) => {
          const hasComment = Boolean(col.description?.trim());
          const isColSelected = data.selectedColumn === col.name;
          return (
            <div
              key={col.name}
              title={col.description ?? undefined}
              className={`group/col relative flex h-7 items-center justify-between gap-2 px-3 font-mono text-[11px] transition-colors ${
                isColSelected
                  ? "bg-indigo-50/90 dark:bg-indigo-950/50"
                  : col.isLinked
                    ? accent.rowTint
                    : "hover:bg-muted/40"
              }`}
            >
              <Handle
                type="target"
                position={Position.Left}
                id={`target:left:${col.name}`}
                style={{
                  backgroundColor: col.isLinked || col.isPk ? accentColor : undefined,
                }}
                className={`!-left-1 !size-2 !border-2 !border-card transition-transform ${
                  col.isLinked || col.isPk ? "" : "!bg-slate-300 dark:!bg-slate-600"
                }`}
              />
              <Handle
                type="source"
                position={Position.Left}
                id={`source:left:${col.name}`}
                className="!-left-1 !size-2 !opacity-0"
              />

              <div className="flex min-w-0 flex-1 items-center gap-1.5">
                {col.isPk ? (
                  <KeyRound
                    className="size-3 shrink-0 text-amber-500"
                    aria-label="PK"
                  />
                ) : col.isFk ? (
                  <Link2
                    className={`size-3 shrink-0 ${accent.iconText}`}
                    aria-label="FK"
                  />
                ) : (
                  <span className="inline-block size-3 shrink-0" aria-hidden />
                )}
                <button
                  type="button"
                  onClick={(event) => {
                    event.stopPropagation();
                    data.onSelectColumn?.(data.tableName, col.name);
                  }}
                  className={`nodrag nopan truncate text-left hover:underline ${
                    col.isPk || col.isFk ? "font-semibold text-foreground" : "text-foreground/90"
                  }`}
                >
                  {col.name}
                </button>
                {col.hidden && (
                  <EyeOff
                    className="size-3 shrink-0 text-muted-foreground/80"
                    aria-label="Oculta"
                  />
                )}
              </div>

              <div className="flex shrink-0 items-center gap-1.5">
                <span className="text-[10px] tabular-nums text-muted-foreground">
                  {col.type ?? col.role ?? ""}
                </span>
                <button
                  type="button"
                  onClick={(event) => {
                    event.stopPropagation();
                    data.onSelectColumn?.(data.tableName, col.name);
                  }}
                  aria-label={
                    hasComment ? data.hasCommentLabel(col.name) : data.noCommentLabel(col.name)
                  }
                  title={hasComment ? (col.description ?? undefined) : data.noCommentTitle}
                  className={`nodrag nopan inline-flex size-5 items-center justify-center rounded transition-colors ${
                    hasComment
                      ? "bg-indigo-50 text-[#4F46E5] hover:bg-indigo-100 dark:bg-indigo-950/60 dark:text-cyan-400 dark:hover:bg-indigo-900/70"
                      : "text-muted-foreground/35 hover:bg-muted hover:text-muted-foreground"
                  }`}
                >
                  <MessageSquareText className="size-3" aria-hidden />
                </button>
              </div>

              <Handle
                type="source"
                position={Position.Right}
                id={`source:right:${col.name}`}
                style={{
                  backgroundColor: col.isFk || col.isLinked ? accentColor : undefined,
                }}
                className={`!-right-1 !size-2 !border-2 !border-card transition-transform ${
                  col.isFk || col.isLinked ? "" : "!bg-slate-300 dark:!bg-slate-600"
                }`}
              />
              <Handle
                type="target"
                position={Position.Right}
                id={`target:right:${col.name}`}
                className="!-right-1 !size-2 !opacity-0"
              />
            </div>
          );
        })}
      </div>

      {hiddenCount > 0 && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className={`nodrag nopan w-full border-t border-border/60 bg-muted/30 px-3 py-1.5 text-center text-[11px] font-medium transition-colors hover:bg-muted ${accent.iconText}`}
        >
          {expanded ? data.showLessLabel : data.showMoreLabel(hiddenCount)}
        </button>
      )}
    </div>
  );
}

function SchemaDataFlowEdge({
  id,
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  markerEnd,
}: EdgeProps<SchemaFlowEdge>) {
  const { screenToFlowPosition, getNode } = useReactFlow();
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const suppressClickRef = useRef(false);

  useEffect(() => {
    return () => {
      dragCleanupRef.current?.();
    };
  }, []);

  const edgeIndex = data?.edgeIndex ?? 0;
  const customWaypoint = data?.waypoint ?? null;
  const sourceRect = data?.sourceRect;
  const targetRect = data?.targetRect;

  const effSource =
    data?.sourceRatio != null && sourceRect && data?.sourceSide
      ? resolvePerimeterAnchorPoint(sourceRect, data.sourceSide, data.sourceRatio)
      : {
          ...applyEdgeEndpointSlotOffset(
            { x: sourceX, y: sourceY },
            sourcePosition,
            sourceRect,
            data?.sourceSlotOffset ?? 0,
          ),
          position: sourcePosition,
        };

  const effTarget =
    data?.targetRatio != null && targetRect && data?.targetSide
      ? resolvePerimeterAnchorPoint(targetRect, data.targetSide, data.targetRatio)
      : {
          ...applyEdgeEndpointSlotOffset(
            { x: targetX, y: targetY },
            targetPosition,
            targetRect,
            data?.targetSlotOffset ?? 0,
          ),
          position: targetPosition,
        };

  const [edgePath, labelX, labelY] = customWaypoint
    ? buildCustomWaypointEdgePath({
        sourceX: effSource.x,
        sourceY: effSource.y,
        sourcePosition: effSource.position,
        targetX: effTarget.x,
        targetY: effTarget.y,
        targetPosition: effTarget.position,
        waypoint: customWaypoint,
      })
    : getSmoothStepPath({
        sourceX: effSource.x,
        sourceY: effSource.y,
        sourcePosition: effSource.position,
        targetX: effTarget.x,
        targetY: effTarget.y,
        targetPosition: effTarget.position,
        borderRadius: 16,
        offset: 22 + (edgeIndex % 3) * 10,
      });

  const sourceColor = data?.sourceColor ?? "#2563EB";
  const targetColor = data?.targetColor ?? "#DC2626";
  const isRelated = data?.isRelated ?? false;
  const isSelected = data?.isSelected ?? false;
  const dimmed = data?.dimmed ?? false;
  const animatedFlow = data?.animatedFlow ?? true;
  const isDark = data?.isDark ?? false;
  const relKey = data?.relKey ?? id;

  const labelPos = customWaypoint
    ? { x: labelX, y: labelY }
    : data?.labelText
      ? resolveClearEdgeLabelPosition({
          edgePath,
          defaultX: labelX,
          defaultY: labelY,
          sourceX: effSource.x,
          sourceY: effSource.y,
          targetX: effTarget.x,
          targetY: effTarget.y,
          labelText: data.labelText,
          obstacles: data.nodeRects ?? [],
        })
      : { x: labelX, y: labelY };

  const startEdgeDrag = useCallback(
    (event: React.PointerEvent<Element>) => {
      if (event.button !== 0 || !data?.onMoveEdge) return;
      event.stopPropagation();
      event.preventDefault();
      dragCleanupRef.current?.();

      const startX = event.clientX;
      const startY = event.clientY;
      let dragged = false;

      const handlePointerMove = (moveEvent: PointerEvent) => {
        if (!dragged && Math.hypot(moveEvent.clientX - startX, moveEvent.clientY - startY) < 4) {
          return;
        }
        dragged = true;
        const flowPt = screenToFlowPosition({ x: moveEvent.clientX, y: moveEvent.clientY });
        data.onMoveEdge?.(id, relKey, flowPt, false);
      };

      const cleanup = () => {
        window.removeEventListener("pointermove", handlePointerMove);
        window.removeEventListener("pointerup", handlePointerUp);
        window.removeEventListener("pointercancel", handlePointerUp);
        dragCleanupRef.current = null;
      };

      const handlePointerUp = (upEvent: PointerEvent) => {
        cleanup();
        if (dragged) {
          suppressClickRef.current = true;
          const flowPt = screenToFlowPosition({ x: upEvent.clientX, y: upEvent.clientY });
          data.onMoveEdge?.(id, relKey, flowPt, true);
          window.setTimeout(() => {
            suppressClickRef.current = false;
          }, 0);
        }
      };

      dragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", handlePointerMove);
      window.addEventListener("pointerup", handlePointerUp);
      window.addEventListener("pointercancel", handlePointerUp);
    },
    [data, id, relKey, screenToFlowPosition],
  );

  const startEndpointDrag = useCallback(
    (event: React.PointerEvent<Element>, end: "source" | "target") => {
      if (event.button !== 0 || !data?.onMoveEdgeEndpoint) return;
      event.stopPropagation();
      event.preventDefault();
      dragCleanupRef.current?.();

      const nodeId = end === "source" ? source : target;
      const fallbackRect = end === "source" ? data?.sourceRect : data?.targetRect;

      const resolveLiveRect = (): DiagramNodeRect | undefined => {
        const liveNode = getNode(nodeId);
        if (liveNode) {
          const w = liveNode.measured?.width ?? fallbackRect?.width ?? DIAGRAM_NODE_WIDTH;
          const h = liveNode.measured?.height ?? fallbackRect?.height ?? 180;
          return {
            id: nodeId,
            x: liveNode.position.x,
            y: liveNode.position.y,
            width: w,
            height: h,
          };
        }
        return fallbackRect;
      };

      const startX = event.clientX;
      const startY = event.clientY;
      let dragged = false;

      const applyDrag = (clientX: number, clientY: number, commit: boolean) => {
        const rect = resolveLiveRect();
        if (!rect) return;
        const flowPt = screenToFlowPosition({ x: clientX, y: clientY });
        const { side, ratio } = projectPointToNodePerimeter(flowPt, rect);
        data.onMoveEdgeEndpoint?.(id, relKey, end, side, ratio, commit);
      };

      const handlePointerMove = (moveEvent: PointerEvent) => {
        if (!dragged && Math.hypot(moveEvent.clientX - startX, moveEvent.clientY - startY) < 3) {
          return;
        }
        dragged = true;
        applyDrag(moveEvent.clientX, moveEvent.clientY, false);
      };

      const cleanup = () => {
        window.removeEventListener("pointermove", handlePointerMove);
        window.removeEventListener("pointerup", handlePointerUp);
        window.removeEventListener("pointercancel", handlePointerUp);
        dragCleanupRef.current = null;
      };

      const handlePointerUp = (upEvent: PointerEvent) => {
        cleanup();
        if (dragged) {
          suppressClickRef.current = true;
          applyDrag(upEvent.clientX, upEvent.clientY, true);
          window.setTimeout(() => {
            suppressClickRef.current = false;
          }, 0);
        }
      };

      dragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", handlePointerMove);
      window.addEventListener("pointerup", handlePointerUp);
      window.addEventListener("pointercancel", handlePointerUp);
    },
    [data, getNode, id, relKey, screenToFlowPosition, source, target],
  );

  const safeId = id.replace(/[^a-zA-Z0-9_-]/g, "_");
  const gradId = `edge-grad-${safeId}`;
  const pathId = `edge-path-${safeId}`;
  const strokeWidth = isSelected ? 3.4 : isRelated ? 3 : 2.2;
  const opacity = dimmed ? 0.2 : 0.96;

  return (
    <>
      <defs>
        <linearGradient
          id={gradId}
          gradientUnits="userSpaceOnUse"
          x1={effSource.x}
          y1={effSource.y}
          x2={effTarget.x}
          y2={effTarget.y}
        >
          <stop offset="0%" stopColor={sourceColor} />
          <stop offset="48%" stopColor={sourceColor} />
          <stop offset="52%" stopColor={targetColor} />
          <stop offset="100%" stopColor={targetColor} />
        </linearGradient>
      </defs>

      <g style={{ opacity }}>
        {/* Área interactiva ampliada: clic para seleccionar o arrastre directo para mover la línea */}
        <path
          d={edgePath}
          fill="none"
          stroke="transparent"
          strokeWidth={24}
          onPointerDown={startEdgeDrag}
          onClick={(event) => {
            if (suppressClickRef.current) {
              event.stopPropagation();
              event.preventDefault();
            }
          }}
          className={`nodrag nopan ${
            isSelected ? "cursor-grab active:cursor-grabbing" : "cursor-pointer"
          }`}
        />

        {/* Halo sutil de la conexión */}
        <path
          d={edgePath}
          fill="none"
          stroke={`url(#${gradId})`}
          strokeWidth={isSelected ? 9 : isRelated ? 7.5 : 5}
          strokeOpacity={isSelected ? 0.28 : isRelated ? 0.2 : 0.1}
          strokeLinecap="round"
        />

        {/* Trazo principal: sale con color de la tabla origen y cambia al color de la tabla destino */}
        <path
          id={pathId}
          d={edgePath}
          fill="none"
          stroke={`url(#${gradId})`}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={animatedFlow ? "9 5" : undefined}
          markerEnd={markerEnd}
          className={animatedFlow && !dimmed ? "animate-er-flow" : undefined}
        />

        {/* Paquetes de datos en movimiento desde el color origen hacia el destino */}
        {animatedFlow && !dimmed && (
          <>
            <circle r={isRelated || isSelected ? 4.5 : 3.7} fill={sourceColor} stroke="#FFFFFF" strokeWidth={1.2}>
              <animateMotion dur="2.4s" repeatCount="indefinite" rotate="auto">
                <mpath href={`#${pathId}`} />
              </animateMotion>
            </circle>
            <circle r={isRelated || isSelected ? 3.5 : 2.8} fill={targetColor} stroke="#FFFFFF" strokeWidth={1}>
              <animateMotion dur="2.4s" begin="1.2s" repeatCount="indefinite" rotate="auto">
                <mpath href={`#${pathId}`} />
              </animateMotion>
            </circle>
          </>
        )}
      </g>

      {(data?.labelText || isSelected) && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${labelPos.x}px,${labelPos.y}px)`,
              pointerEvents: "all",
              zIndex: isSelected || isRelated ? 20 : 10,
              opacity: dimmed ? 0.28 : 1,
            }}
            className="nodrag nopan flex flex-col items-center gap-1"
          >
            {data?.labelText && (
              <button
                type="button"
                onPointerDown={startEdgeDrag}
                onClick={(event) => {
                  event.stopPropagation();
                  if (suppressClickRef.current) return;
                  data?.onSelectEdge?.(id);
                }}
                style={{
                  borderColor: isSelected || isRelated ? targetColor : undefined,
                }}
                className={`nodrag nopan inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold shadow-xs transition-all hover:scale-105 ${
                  isSelected
                    ? "cursor-grab ring-2 ring-indigo-500/70 active:cursor-grabbing"
                    : "cursor-pointer"
                } ${
                  isDark
                    ? "border-slate-700 bg-slate-900/95 text-slate-200"
                    : "border-slate-200 bg-white/95 text-slate-700"
                }`}
              >
                <span
                  className="inline-block size-2 rounded-full"
                  style={{ backgroundColor: sourceColor }}
                  aria-hidden
                />
                <span>{data.labelText}</span>
                <span
                  className="inline-block size-2 rounded-full"
                  style={{ backgroundColor: targetColor }}
                  aria-hidden
                />
              </button>
            )}

            {isSelected && (
              <button
                type="button"
                aria-label={data?.dragHandleLabel ?? id}
                title={data?.dragHandleLabel ?? id}
                onPointerDown={startEdgeDrag}
                onClick={(event) => {
                  event.stopPropagation();
                }}
                className="nodrag nopan inline-flex size-6 cursor-grab items-center justify-center rounded-full border-2 border-[#4F46E5] bg-card text-[#4F46E5] shadow-md transition-transform hover:scale-110 active:cursor-grabbing dark:border-cyan-400 dark:text-cyan-300"
              >
                <Move className="size-3" aria-hidden />
              </button>
            )}
          </div>
        </EdgeLabelRenderer>
      )}

      {isSelected && (
        <EdgeLabelRenderer>
          <button
            type="button"
            aria-label={data?.dragSourceLabel ?? id}
            title={data?.dragSourceLabel ?? id}
            onPointerDown={(event) => startEndpointDrag(event, "source")}
            onClick={(event) => event.stopPropagation()}
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${effSource.x}px,${effSource.y}px)`,
              pointerEvents: "all",
              zIndex: 25,
              backgroundColor: sourceColor,
            }}
            className="nodrag nopan inline-flex size-4 cursor-grab items-center justify-center rounded-full border-2 border-white shadow-md ring-2 ring-[#4F46E5]/70 transition-transform hover:scale-125 active:cursor-grabbing dark:border-slate-950 dark:ring-cyan-400/80"
          />
          <button
            type="button"
            aria-label={data?.dragTargetLabel ?? id}
            title={data?.dragTargetLabel ?? id}
            onPointerDown={(event) => startEndpointDrag(event, "target")}
            onClick={(event) => event.stopPropagation()}
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${effTarget.x}px,${effTarget.y}px)`,
              pointerEvents: "all",
              zIndex: 25,
              backgroundColor: targetColor,
            }}
            className="nodrag nopan inline-flex size-4 cursor-grab items-center justify-center rounded-full border-2 border-white shadow-md ring-2 ring-[#4F46E5]/70 transition-transform hover:scale-125 active:cursor-grabbing dark:border-slate-950 dark:ring-cyan-400/80"
          />
        </EdgeLabelRenderer>
      )}
    </>
  );
}

const nodeTypes = { schemaTable: SchemaTableNode };
const edgeTypes = { schemaFlow: SchemaDataFlowEdge };

interface SchemaFlowProps {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  storageKey?: string;
  onAskTable?: (tableName: string) => void;
  onTableColorChange?: (tableName: string, colorId: string | null) => void;
  onSaveTableAnnotations?: (payload: SaveTableAnnotationsInput) => Promise<void> | void;
}

interface TableSideInspectorProps {
  table: SemanticTableSummary;
  accent: SchemaTableColorTheme;
  isDark: boolean;
  locale: string;
  hasColorConflict: boolean;
  activeColumn: string | null;
  relations: Array<{ rel: SemanticRelationshipSummary; edgeId: string }>;
  onClose: () => void;
  onSelectColumn: (colName: string) => void;
  onPickColor: (colorId: string | null) => void;
  onSelectRelation: (edgeId: string) => void;
  onSaveAnnotations: (payload: {
    description: string | null;
    columnComments: Record<string, string | null>;
  }) => Promise<boolean>;
  onAskTable?: (tableName: string) => void;
}

function TableSideInspector({
  table,
  accent,
  isDark,
  locale,
  hasColorConflict,
  activeColumn,
  relations,
  onClose,
  onSelectColumn,
  onPickColor,
  onSelectRelation,
  onSaveAnnotations,
  onAskTable,
}: TableSideInspectorProps) {
  const { t } = useI18n();
  const [tableComment, setTableComment] = useState(() => table.description ?? "");
  const [columnDrafts, setColumnDrafts] = useState<Record<string, string>>(() =>
    Object.fromEntries((table.columns ?? []).map((c) => [c.name, c.description ?? ""])),
  );
  const [saveState, setSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");

  const columns = table.columns ?? [];
  const selectedColumnMeta =
    activeColumn && columns.some((c) => c.name === activeColumn) ? activeColumn : null;
  const accentHex = isDark ? accent.strokeDark : accent.strokeLight;

  const handleSave = async () => {
    setSaveState("saving");
    const cleanTableComment = tableComment.trim() === "" ? null : tableComment.trim();
    const columnComments: Record<string, string | null> = {};
    for (const col of columns) {
      const val = (columnDrafts[col.name] ?? "").trim();
      columnComments[col.name] = val === "" ? null : val;
    }
    const ok = await onSaveAnnotations({
      description: cleanTableComment,
      columnComments,
    });
    setSaveState(ok ? "saved" : "error");
  };

  return (
    <aside
      aria-label={table.name}
      className="flex h-full w-80 shrink-0 flex-col border-l border-border bg-card text-card-foreground shadow-lg sm:w-96"
    >
      {/* Cabecera de la tabla seleccionada */}
      <div className={`flex items-start justify-between gap-2 border-b border-border px-4 py-3 ${accent.headerBg}`}>
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span
              className="inline-block size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: accentHex }}
              aria-hidden
            />
            <Database className={`size-4 shrink-0 ${accent.iconText}`} aria-hidden />
            <h3 className="truncate font-mono text-sm font-semibold text-foreground">
              {table.name}
            </h3>
            <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
              {columns.length} col
            </span>
          </div>
          {onAskTable && (
            <Button
              type="button"
              size="sm"
              onClick={() => onAskTable(table.name)}
              className="mt-2 h-7 gap-1.5 bg-[#4F46E5] px-2.5 text-xs text-white hover:bg-[#4338CA] whitespace-nowrap shrink-0"
            >
              <MessageSquare className="size-3.5" aria-hidden />
              <span>{t("chat.diagramAskTable", { table: table.name })}</span>
            </Button>
          )}
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label={t("chat.diagramPanelClose")}
          className="rounded-md p-1 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
        {/* Selector de color */}
        <div>
          <p className="mb-2 text-xs font-semibold text-foreground">
            {t("chat.diagramColorLabel")}
          </p>
          <div className="flex flex-wrap items-center gap-1.5" aria-label={t("chat.diagramColorLabel")}>
            {SCHEMA_TABLE_PALETTE.map((swatch) => {
              const swatchHex = isDark ? swatch.strokeDark : swatch.strokeLight;
              const active = accent.id === swatch.id;
              const label = locale === "en" ? swatch.labelEn : swatch.labelEs;
              return (
                <button
                  key={swatch.id}
                  type="button"
                  title={label}
                  aria-label={label}
                  aria-pressed={active}
                  onClick={() => onPickColor(swatch.id)}
                  className={`size-5 rounded-full border transition-transform hover:scale-110 ${
                    active
                      ? "scale-110 ring-2 ring-foreground/70 ring-offset-2 ring-offset-card"
                      : "border-white/70 dark:border-slate-800"
                  }`}
                  style={{ backgroundColor: swatchHex }}
                />
              );
            })}
            <button
              type="button"
              onClick={() => onPickColor(null)}
              className="ml-1 rounded-md border border-border px-2 py-0.5 text-[11px] font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
            >
              {t("chat.diagramColorAuto")}
            </button>
          </div>
          {hasColorConflict && (
            <p className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-300">
              {t("chat.diagramColorTableConflict")}
            </p>
          )}
        </div>

        {/* Comentario de tabla enviado a la IA */}
        <div>
          <label
            htmlFor="diagram-table-comment"
            className="mb-1.5 block text-xs font-semibold text-foreground"
          >
            {t("chat.diagramTableComment")}
          </label>
          <textarea
            id="diagram-table-comment"
            rows={3}
            value={tableComment}
            onChange={(event) => {
              setTableComment(event.target.value);
              if (saveState === "saved" || saveState === "error") setSaveState("idle");
            }}
            placeholder={t("chat.diagramTableCommentPlaceholder")}
            className="w-full resize-y rounded-lg border border-input bg-background px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
          />
        </div>

        {/* Comentario de columna seleccionada */}
        <div className="rounded-lg border border-border bg-muted/25 p-3">
          {selectedColumnMeta ? (
            <>
              <label
                htmlFor="diagram-column-comment"
                className="mb-1.5 flex items-center gap-1.5 font-mono text-xs font-semibold text-foreground"
              >
                <MessageSquareText className="size-3.5 text-[#4F46E5] dark:text-cyan-400" aria-hidden />
                <span>{t("chat.diagramColumnComment", { column: selectedColumnMeta })}</span>
              </label>
              <textarea
                id="diagram-column-comment"
                rows={3}
                value={columnDrafts[selectedColumnMeta] ?? ""}
                onChange={(event) => {
                  const val = event.target.value;
                  setColumnDrafts((prev) => ({ ...prev, [selectedColumnMeta]: val }));
                  if (saveState === "saved" || saveState === "error") setSaveState("idle");
                }}
                placeholder={t("chat.diagramColumnCommentPlaceholder")}
                className="w-full resize-y rounded-lg border border-input bg-background px-2.5 py-2 text-xs text-foreground placeholder:text-muted-foreground focus:border-[#4F46E5] focus:outline-none focus:ring-1 focus:ring-[#4F46E5]"
              />
            </>
          ) : (
            <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <MessageSquareText className="size-3.5 shrink-0" aria-hidden />
              <span>{t("chat.diagramSelectColumnHint")}</span>
            </p>
          )}
        </div>

        {/* Guardar comentarios */}
        <div className="flex items-center justify-between gap-2">
          <Button
            type="button"
            size="sm"
            disabled={saveState === "saving"}
            onClick={() => void handleSave()}
            className="h-8 gap-1.5 bg-[#4F46E5] px-3 text-xs text-white hover:bg-[#4338CA] whitespace-nowrap shrink-0"
          >
            <Check className="size-3.5" aria-hidden />
            <span>
              {saveState === "saving"
                ? t("chat.diagramSavingAnnotations")
                : t("chat.diagramSaveAnnotations")}
            </span>
          </Button>
          {saveState === "saved" && (
            <span className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
              {t("chat.diagramSavedAnnotations")}
            </span>
          )}
          {saveState === "error" && (
            <span className="text-xs font-medium text-destructive">
              Error al guardar
            </span>
          )}
        </div>

        {/* Lista de columnas con indicador de comentario */}
        <div>
          <p className="mb-2 text-xs font-semibold text-foreground">
            {t("chat.diagramColumnsList", { count: columns.length })}
          </p>
          <div className="max-h-56 divide-y divide-border/60 overflow-y-auto rounded-lg border border-border bg-background">
            {columns.map((col) => {
              const hasComment = Boolean((columnDrafts[col.name] ?? "").trim());
              const isSelectedCol = selectedColumnMeta === col.name;
              return (
                <button
                  key={col.name}
                  type="button"
                  onClick={() => onSelectColumn(col.name)}
                  className={`flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left transition-colors ${
                    isSelectedCol
                      ? "bg-indigo-50 text-foreground dark:bg-indigo-950/50"
                      : "hover:bg-muted/50"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span className="truncate font-mono text-xs font-medium text-foreground">
                        {col.name}
                      </span>
                      <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                        {col.type ?? col.role ?? ""}
                      </span>
                    </div>
                    {hasComment && (
                      <p className="truncate text-[11px] text-muted-foreground">
                        {columnDrafts[col.name]}
                      </p>
                    )}
                  </div>
                  <MessageSquareText
                    className={`size-3.5 shrink-0 ${
                      hasComment
                        ? "text-[#4F46E5] dark:text-cyan-400"
                        : "text-muted-foreground/40"
                    }`}
                    aria-hidden
                  />
                </button>
              );
            })}
          </div>
        </div>

        {/* Relaciones de esta tabla */}
        {relations.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-semibold text-foreground">
              {t("chat.diagramFlowLegend")}
            </p>
            <div className="flex flex-col gap-1.5">
              {relations.map(({ rel, edgeId }) => (
                <button
                  key={edgeId}
                  type="button"
                  onClick={() => onSelectRelation(edgeId)}
                  className="rounded-md border border-border bg-background px-2.5 py-1.5 text-left font-mono text-[11px] text-muted-foreground transition-colors hover:border-[#4F46E5]/50 hover:text-foreground"
                >
                  {rel.from} → {rel.to}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}

interface SchemaFlowInnerProps extends SchemaFlowProps {
  resolvedStorageKey: string;
}

function SchemaFlowInner({
  tables,
  relationships,
  resolvedStorageKey,
  onAskTable,
  onTableColorChange,
  onSaveTableAnnotations,
}: SchemaFlowInnerProps) {
  const { locale, t } = useI18n();
  const { resolvedTheme } = useTheme();
  const { fitView, getNodes } = useReactFlow<SchemaFlowNode, SchemaFlowEdge>();

  const [layoutMode, setLayoutMode] = useState<LayoutMode>(
    () => readStoredLayout(resolvedStorageKey)?.layoutMode ?? "flow",
  );
  const [toolbarOpen, setToolbarOpen] = useState(false);
  const [minimapOpen, setMinimapOpen] = useState(false);
  const [exportSaved, setExportSaved] = useState(false);
  const [animatedEdges, setAnimatedEdges] = useState(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return true;
    return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  const [search, setSearch] = useState("");
  const [selectedTable, setSelectedTable] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [edgeSideOverrides, setEdgeSideOverrides] = useState<Record<string, EdgeSidePreference>>(
    () => readStoredLayout(resolvedStorageKey)?.edgeSides ?? {},
  );
  const [edgeWaypoints, setEdgeWaypoints] = useState<Record<string, { x: number; y: number }>>(
    () => readStoredLayout(resolvedStorageKey)?.edgeWaypoints ?? {},
  );
  const edgeSideOverridesRef = useRef<Record<string, EdgeSidePreference>>({});
  const edgeWaypointsRef = useRef<Record<string, { x: number; y: number }>>({});
  const positionsRef = useRef<Record<string, { x: number; y: number }>>({});
  useEffect(() => {
    edgeSideOverridesRef.current = edgeSideOverrides;
  }, [edgeSideOverrides]);
  useEffect(() => {
    edgeWaypointsRef.current = edgeWaypoints;
  }, [edgeWaypoints]);

  const [localColorOverrides, setLocalColorOverrides] = useState<Record<string, string | null>>({});
  const [localTableDescriptions, setLocalTableDescriptions] = useState<Record<string, string | null>>({});
  const [localColumnComments, setLocalColumnComments] = useState<
    Record<string, Record<string, string | null>>
  >({});

  const isDark = resolvedTheme === "dark";

  const handleSelectEdge = useCallback((edgeId: string) => {
    setSelectedEdgeId((prev) => (prev === edgeId ? null : edgeId));
  }, []);

  const handleMoveEdge = useCallback(
    (edgeId: string, relKey: string, point: { x: number; y: number }, commit: boolean) => {
      const rounded = { x: Math.round(point.x), y: Math.round(point.y) };
      const nextWaypoints = { ...edgeWaypointsRef.current, [relKey]: rounded };
      edgeWaypointsRef.current = nextWaypoints;
      setSelectedEdgeId(edgeId);
      setEdgeWaypoints(nextWaypoints);
      if (commit) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: edgeSideOverridesRef.current,
          edgeWaypoints: nextWaypoints,
        });
      }
    },
    [resolvedStorageKey, layoutMode],
  );

  const handleMoveEdgeEndpoint = useCallback(
    (
      edgeId: string,
      relKey: string,
      end: "source" | "target",
      side: EdgeSide,
      ratio: number,
      commit: boolean,
    ) => {
      const current = edgeSideOverridesRef.current[relKey] ?? {};
      const nextPref: EdgeSidePreference = {
        ...current,
        ...(end === "source"
          ? { sourceSide: side, sourceRatio: ratio }
          : { targetSide: side, targetRatio: ratio }),
      };
      const nextSides = { ...edgeSideOverridesRef.current, [relKey]: nextPref };
      edgeSideOverridesRef.current = nextSides;
      setSelectedEdgeId(edgeId);
      setEdgeSideOverrides(nextSides);
      if (commit) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: nextSides,
          edgeWaypoints: edgeWaypointsRef.current,
        });
      }
    },
    [resolvedStorageKey, layoutMode],
  );

  const handleSelectColumn = useCallback((tableName: string, columnName: string) => {
    setSelectedEdgeId(null);
    setSelectedTable(tableName);
    setSelectedColumn(columnName);
  }, []);

  const effectiveTables = useMemo(
    () =>
      tables.map((tbl) => {
        const hasDescOverride = Object.prototype.hasOwnProperty.call(
          localTableDescriptions,
          tbl.name,
        );
        const colOverrides = localColumnComments[tbl.name];
        return {
          ...tbl,
          color: Object.prototype.hasOwnProperty.call(localColorOverrides, tbl.name)
            ? localColorOverrides[tbl.name]
            : tbl.color,
          description: hasDescOverride ? localTableDescriptions[tbl.name] : tbl.description,
          columns: (tbl.columns ?? []).map((c) =>
            colOverrides && Object.prototype.hasOwnProperty.call(colOverrides, c.name)
              ? { ...c, description: colOverrides[c.name] }
              : c,
          ),
        };
      }),
    [tables, localColorOverrides, localTableDescriptions, localColumnComments],
  );

  const tableAccentMap = useMemo(
    () => resolveTableThemeMap(effectiveTables, relationships),
    [effectiveTables, relationships],
  );

  const colorConflicts = useMemo(
    () => findTableColorConflicts(effectiveTables, relationships, tableAccentMap),
    [effectiveTables, relationships, tableAccentMap],
  );

  const fkSet = useMemo(() => {
    const set = new Set<string>();
    for (const rel of relationships) {
      set.add(rel.from.trim());
    }
    return set;
  }, [relationships]);

  const linkedColumnSet = useMemo(() => {
    const set = new Set<string>();
    for (const rel of relationships) {
      set.add(rel.from.trim());
      set.add(rel.to.trim());
    }
    return set;
  }, [relationships]);

  const buildNodes = useCallback(
    (
      mode: LayoutMode,
      query: string,
      activeTable: string | null,
      activeColumn: string | null,
      darkMode: boolean,
      savedPositions?: Record<string, { x: number; y: number }>,
    ): SchemaFlowNode[] => {
      const positions = computePositions(effectiveTables, relationships, mode);
      const q = query.trim().toLowerCase();

      return effectiveTables.map((tbl) => {
        const accent = tableAccentMap.get(tbl.name) ?? SCHEMA_TABLE_PALETTE[0]!;
        const accentColor = darkMode ? accent.strokeDark : accent.strokeLight;
        const pkSet = new Set(tbl.primary_key ?? []);
        const cols: TableColumnItem[] = (tbl.columns ?? []).map((c) => {
          const full = `${tbl.name}.${c.name}`;
          const isPk = pkSet.has(c.name) || (pkSet.size === 0 && c.name === "id");
          const isFk = fkSet.has(full);
          const isLinked = linkedColumnSet.has(full);
          return {
            name: c.name,
            type: c.type,
            role: c.role,
            description: c.description,
            hidden: c.hidden,
            isPk,
            isFk,
            isLinked,
          };
        });

        const matchesSearch =
          q === "" ||
          tbl.name.toLowerCase().includes(q) ||
          (tbl.description ?? "").toLowerCase().includes(q) ||
          cols.some((c) => c.name.toLowerCase().includes(q));

        const relatedToSelected =
          activeTable !== null &&
          (tbl.name === activeTable ||
            relationships.some((rel) => {
              const fromTbl = parseRef(rel.from).table;
              const toTbl = parseRef(rel.to).table;
              return (
                (fromTbl === activeTable && toTbl === tbl.name) ||
                (toTbl === activeTable && fromTbl === tbl.name)
              );
            }));

        const saved = savedPositions?.[tbl.name];
        const position = saved ?? positions.get(tbl.name) ?? { x: 40, y: 40 };

        return {
          id: tbl.name,
          type: "schemaTable",
          position,
          data: {
            tableName: tbl.name,
            description: tbl.description,
            columns: cols,
            totalColumns: cols.length,
            accent,
            accentColor,
            dimmed: q !== "" ? !matchesSearch : activeTable !== null && !relatedToSelected,
            highlighted: (q !== "" && matchesSearch) || tbl.name === activeTable,
            selectedColumn: tbl.name === activeTable ? activeColumn : null,
            onSelectColumn: handleSelectColumn,
            hasCommentLabel: (column: string) => t("chat.diagramColumnHasComment", { column }),
            noCommentLabel: (column: string) => t("chat.diagramColumnNoCommentAria", { column }),
            noCommentTitle: t("chat.diagramColumnNoComment"),
            showMoreLabel: (count: number) => t("chat.diagramShowMore", { count }),
            showLessLabel: t("chat.diagramShowLess"),
          },
        };
      });
    },
    [effectiveTables, relationships, tableAccentMap, fkSet, linkedColumnSet, handleSelectColumn, t],
  );

  const buildEdges = useCallback(
    (
      activeTable: string | null,
      activeEdgeId: string | null,
      animate: boolean,
      darkMode: boolean,
      positionsMap: Record<string, { x: number; y: number }>,
      sideOverrides: Record<string, EdgeSidePreference>,
      waypointsMap: Record<string, { x: number; y: number }>,
    ): SchemaFlowEdge[] => {
      const tableColMap = new Map(
        effectiveTables.map((tbl) => [
          tbl.name,
          new Map((tbl.columns ?? []).map((c, idx) => [c.name, idx])),
        ]),
      );
      const tableHeightMap = new Map(
        effectiveTables.map((tbl) => [
          tbl.name,
          estimateDiagramNodeHeight((tbl.columns ?? []).length, Boolean(tbl.description)),
        ]),
      );

      const nodeRects: DiagramNodeRect[] = effectiveTables.map((tbl) => {
        const pos = positionsMap[tbl.name] ?? { x: 40, y: 40 };
        return {
          id: tbl.name,
          x: pos.x,
          y: pos.y,
          width: DIAGRAM_NODE_WIDTH,
          height: tableHeightMap.get(tbl.name) ?? 180,
        };
      });
      const rectByTable = new Map(nodeRects.map((r) => [r.id, r]));

      interface EdgeDraft {
        rel: SemanticRelationshipSummary;
        idx: number;
        from: { table: string; column: string };
        to: { table: string; column: string };
        edgeId: string;
        relKey: string;
        sourceSide: EdgeSide;
        targetSide: EdgeSide;
        sourceRatio: number | null;
        targetRatio: number | null;
        sourceHandle: string;
        targetHandle: string;
        sourcePortKey: string | null;
        targetPortKey: string | null;
      }

      const drafts: EdgeDraft[] = [];
      const portGroups = new Map<string, string[]>();

      const registerPort = (portKey: string, token: string) => {
        const list = portGroups.get(portKey);
        if (list) list.push(token);
        else portGroups.set(portKey, [token]);
      };

      relationships.forEach((rel, idx) => {
        const from = parseRef(rel.from);
        const to = parseRef(rel.to);
        if (!from.table || !to.table) return;

        const edgeId = `rel-${idx}-${rel.from}-${rel.to}`;
        const relKey = makeRelationKey(rel);
        const fromColIdx = tableColMap.get(from.table)?.get(from.column);
        const toColIdx = tableColMap.get(to.table)?.get(to.column);
        const fromHasVisibleCol =
          fromColIdx !== undefined && fromColIdx < DIAGRAM_MAX_COLLAPSED_COLUMNS;
        const toHasVisibleCol =
          toColIdx !== undefined && toColIdx < DIAGRAM_MAX_COLLAPSED_COLUMNS;

        const autoSides = resolveAutoEdgeSides(
          positionsMap[from.table],
          tableHeightMap.get(from.table) ?? 180,
          positionsMap[to.table],
          tableHeightMap.get(to.table) ?? 180,
          from.table === to.table,
        );
        const override = sideOverrides[relKey];
        const sourceSide = override?.sourceSide ?? autoSides.sourceSide;
        const targetSide = override?.targetSide ?? autoSides.targetSide;
        const sourceRatio = override?.sourceRatio ?? null;
        const targetRatio = override?.targetRatio ?? null;

        const sourceAnchor =
          (sourceSide === "left" || sourceSide === "right") && fromHasVisibleCol
            ? from.column
            : "__table__";
        const targetAnchor =
          (targetSide === "left" || targetSide === "right") && toHasVisibleCol
            ? to.column
            : "__table__";

        const sourceHandle = `source:${sourceSide}:${sourceAnchor}`;
        const targetHandle = `target:${targetSide}:${targetAnchor}`;

        const sourcePortKey =
          sourceRatio == null ? `${from.table}:${sourceSide}:${sourceAnchor}` : null;
        const targetPortKey =
          targetRatio == null ? `${to.table}:${targetSide}:${targetAnchor}` : null;

        if (sourcePortKey) registerPort(sourcePortKey, `${edgeId}:src`);
        if (targetPortKey) registerPort(targetPortKey, `${edgeId}:tgt`);

        drafts.push({
          rel,
          idx,
          from,
          to,
          edgeId,
          relKey,
          sourceSide,
          targetSide,
          sourceRatio,
          targetRatio,
          sourceHandle,
          targetHandle,
          sourcePortKey,
          targetPortKey,
        });
      });

      const resolveSlotOffset = (portKey: string | null, token: string, side: EdgeSide): number => {
        if (!portKey) return 0;
        const group = portGroups.get(portKey);
        if (!group || group.length <= 1) return 0;
        const slotIdx = group.indexOf(token);
        if (slotIdx === -1) return 0;
        const isVertical = side === "left" || side === "right";
        const step = isVertical ? (group.length === 2 ? 14 : 10) : 28;
        return Math.round((slotIdx - (group.length - 1) / 2) * step);
      };

      return drafts.map((d) => {
        const isSelected = activeEdgeId === d.edgeId;
        const isRelated =
          isSelected ||
          (activeTable !== null && (d.from.table === activeTable || d.to.table === activeTable));
        const dimmed =
          activeEdgeId !== null
            ? !isSelected
            : activeTable !== null && !isRelated;

        const sourceAccent = tableAccentMap.get(d.from.table) ?? SCHEMA_TABLE_PALETTE[0]!;
        const targetAccent = tableAccentMap.get(d.to.table) ?? SCHEMA_TABLE_PALETTE[1]!;
        const sourceColor = darkMode ? sourceAccent.strokeDark : sourceAccent.strokeLight;
        const targetColor = darkMode ? targetAccent.strokeDark : targetAccent.strokeLight;
        const relationLabel = `${d.rel.from} → ${d.rel.to}`;

        return {
          id: d.edgeId,
          type: "schemaFlow",
          source: d.from.table,
          target: d.to.table,
          sourceHandle: d.sourceHandle,
          targetHandle: d.targetHandle,
          data: {
            relKey: d.relKey,
            sourceColor,
            targetColor,
            labelText:
              d.from.column && d.to.column
                ? `${d.from.column} → ${d.to.column}`
                : d.rel.type ?? undefined,
            dragHandleLabel: t("chat.diagramEdgeDragHandle", { relation: relationLabel }),
            dragSourceLabel: t("chat.diagramEdgeDragSource", { relation: relationLabel }),
            dragTargetLabel: t("chat.diagramEdgeDragTarget", { relation: relationLabel }),
            sourceSide: d.sourceSide,
            targetSide: d.targetSide,
            sourceRatio: d.sourceRatio,
            targetRatio: d.targetRatio,
            sourceSlotOffset: resolveSlotOffset(d.sourcePortKey, `${d.edgeId}:src`, d.sourceSide),
            targetSlotOffset: resolveSlotOffset(d.targetPortKey, `${d.edgeId}:tgt`, d.targetSide),
            sourceRect: rectByTable.get(d.from.table),
            targetRect: rectByTable.get(d.to.table),
            waypoint: waypointsMap[d.relKey] ?? null,
            animatedFlow: animate,
            isRelated,
            isSelected,
            dimmed,
            isDark: darkMode,
            edgeIndex: d.idx,
            nodeRects,
            onSelectEdge: handleSelectEdge,
            onMoveEdge: handleMoveEdge,
            onMoveEdgeEndpoint: handleMoveEdgeEndpoint,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            width: 16,
            height: 16,
            color: targetColor,
          },
        } satisfies SchemaFlowEdge;
      });
    },
    [
      effectiveTables,
      relationships,
      tableAccentMap,
      handleSelectEdge,
      handleMoveEdge,
      handleMoveEdgeEndpoint,
      t,
    ],
  );

  const [nodes, setNodes, onNodesChange] = useNodesState<SchemaFlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<SchemaFlowEdge>([]);

  const syncPositionsRef = useCallback((nextNodes: SchemaFlowNode[]) => {
    const nextPositions: Record<string, { x: number; y: number }> = {};
    for (const n of nextNodes) {
      nextPositions[n.id] = { x: Math.round(n.position.x), y: Math.round(n.position.y) };
    }
    positionsRef.current = nextPositions;
    return nextPositions;
  }, []);

  // Reconstruir nodos al abrir o cambiar esquema/fuente restaurando posiciones, lados y rutas guardadas
  useEffect(() => {
    const stored = readStoredLayout(resolvedStorageKey);
    const activeMode = stored?.layoutMode ?? layoutMode;
    const activeSides = stored?.edgeSides ?? edgeSideOverridesRef.current;
    edgeSideOverridesRef.current = activeSides;
    const activeWaypoints = stored?.edgeWaypoints ?? edgeWaypointsRef.current;
    edgeWaypointsRef.current = activeWaypoints;
    const nextNodes = buildNodes(
      activeMode,
      search,
      selectedTable,
      selectedColumn,
      isDark,
      stored?.positions,
    );
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(
      buildEdges(
        selectedTable,
        selectedEdgeId,
        animatedEdges,
        isDark,
        nextPositions,
        activeSides,
        activeWaypoints,
      ),
    );
    const timer = window.setTimeout(() => {
      void fitView({ padding: 0.14, duration: 220 });
    }, 30);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tables, relationships, resolvedStorageKey]);

  // Actualizar resaltado / tema / colores / comentarios sin perder posiciones arrastradas
  useEffect(() => {
    const q = search.trim().toLowerCase();
    const effectiveMap = new Map(effectiveTables.map((tbl) => [tbl.name, tbl]));
    setNodes((prev) =>
      prev.map((node) => {
        const latestTable = effectiveMap.get(node.data.tableName);
        const accent = tableAccentMap.get(node.data.tableName) ?? node.data.accent;
        const accentColor = isDark ? accent.strokeDark : accent.strokeLight;
        const latestDesc = latestTable ? latestTable.description : node.data.description;
        const latestCols = latestTable
          ? node.data.columns.map((col) => {
              const matched = (latestTable.columns ?? []).find((c) => c.name === col.name);
              return matched ? { ...col, description: matched.description } : col;
            })
          : node.data.columns;

        const matchesSearch =
          q === "" ||
          node.data.tableName.toLowerCase().includes(q) ||
          (latestDesc ?? "").toLowerCase().includes(q) ||
          latestCols.some((c) => c.name.toLowerCase().includes(q));

        const relatedToSelected =
          selectedTable !== null &&
          (node.data.tableName === selectedTable ||
            relationships.some((rel) => {
              const fromTbl = parseRef(rel.from).table;
              const toTbl = parseRef(rel.to).table;
              return (
                (fromTbl === selectedTable && toTbl === node.data.tableName) ||
                (toTbl === selectedTable && fromTbl === node.data.tableName)
              );
            }));

        return {
          ...node,
          data: {
            ...node.data,
            description: latestDesc,
            columns: latestCols,
            accent,
            accentColor,
            selectedColumn: node.data.tableName === selectedTable ? selectedColumn : null,
            dimmed: q !== "" ? !matchesSearch : selectedTable !== null && !relatedToSelected,
            highlighted: (q !== "" && matchesSearch) || node.data.tableName === selectedTable,
          },
        };
      }),
    );
  }, [
    search,
    selectedTable,
    selectedColumn,
    effectiveTables,
    relationships,
    isDark,
    tableAccentMap,
    setNodes,
  ]);

  useEffect(() => {
    setEdges(
      buildEdges(
        selectedTable,
        selectedEdgeId,
        animatedEdges,
        isDark,
        positionsRef.current,
        edgeSideOverrides,
        edgeWaypoints,
      ),
    );
  }, [
    selectedTable,
    selectedEdgeId,
    animatedEdges,
    isDark,
    edgeSideOverrides,
    edgeWaypoints,
    buildEdges,
    setEdges,
  ]);

  const refreshAutoEdgeHandles = useCallback(() => {
    const nextEdges = buildEdges(
      selectedTable,
      selectedEdgeId,
      animatedEdges,
      isDark,
      positionsRef.current,
      edgeSideOverrides,
      edgeWaypointsRef.current,
    );
    setEdges(nextEdges);
  }, [
    buildEdges,
    selectedTable,
    selectedEdgeId,
    animatedEdges,
    isDark,
    edgeSideOverrides,
    setEdges,
  ]);

  const handleNodesChange: OnNodesChange<SchemaFlowNode> = useCallback(
    (changes) => {
      onNodesChange(changes);
      let hasPositionChange = false;
      let shouldPersist = false;
      for (const change of changes.getByType("position")) {
        hasPositionChange = true;
        if (change.position) {
          positionsRef.current[change.id] = {
            x: Math.round(change.position.x),
            y: Math.round(change.position.y),
          };
        }
        if (change.dragging === false) {
          shouldPersist = true;
        }
      }
      if (hasPositionChange) {
        refreshAutoEdgeHandles();
      }
      if (shouldPersist) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: edgeSideOverrides,
          edgeWaypoints: { ...edgeWaypointsRef.current },
        });
      }
    },
    [onNodesChange, refreshAutoEdgeHandles, resolvedStorageKey, layoutMode, edgeSideOverrides],
  );

  const handleNodeDragStop: OnNodeDrag<SchemaFlowNode> = useCallback(
    (_event, draggedNode, draggedNodes) => {
      const updated = draggedNodes.length > 0 ? draggedNodes : [draggedNode];
      for (const n of updated) {
        positionsRef.current[n.id] = {
          x: Math.round(n.position.x),
          y: Math.round(n.position.y),
        };
      }
      refreshAutoEdgeHandles();
      writeStoredLayout(resolvedStorageKey, {
        layoutMode,
        positions: { ...positionsRef.current },
        edgeSides: edgeSideOverrides,
        edgeWaypoints: { ...edgeWaypointsRef.current },
      });
    },
    [refreshAutoEdgeHandles, resolvedStorageKey, layoutMode, edgeSideOverrides],
  );

  const handleSelectLayout = (nextMode: LayoutMode) => {
    setLayoutMode(nextMode);
    edgeSideOverridesRef.current = {};
    setEdgeSideOverrides({});
    edgeWaypointsRef.current = {};
    setEdgeWaypoints({});
    setSelectedEdgeId(null);
    writeStoredLayout(resolvedStorageKey, {
      layoutMode: nextMode,
      positions: {},
      edgeSides: {},
      edgeWaypoints: {},
    });
    const nextNodes = buildNodes(nextMode, search, selectedTable, selectedColumn, isDark);
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(buildEdges(selectedTable, null, animatedEdges, isDark, nextPositions, {}, {}));
    window.setTimeout(() => {
      void fitView({ padding: 0.14, duration: 220 });
    }, 20);
  };

  const handleResetLayout = () => {
    setSelectedTable(null);
    setSelectedColumn(null);
    setSelectedEdgeId(null);
    edgeSideOverridesRef.current = {};
    setEdgeSideOverrides({});
    edgeWaypointsRef.current = {};
    setEdgeWaypoints({});
    setSearch("");
    writeStoredLayout(resolvedStorageKey, {
      layoutMode,
      positions: {},
      edgeSides: {},
      edgeWaypoints: {},
    });
    const nextNodes = buildNodes(layoutMode, "", null, null, isDark);
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(buildEdges(null, null, animatedEdges, isDark, nextPositions, {}, {}));
    window.setTimeout(() => {
      void fitView({ padding: 0.14, duration: 250 });
    }, 20);
  };

  const handleUpdateEdgeSide = (
    relKey: string,
    end: "sourceSide" | "targetSide",
    choice: EdgeSideChoice,
  ) => {
    const current = edgeSideOverridesRef.current[relKey] ?? {};
    const nextPref: EdgeSidePreference = { ...current };
    const ratioKey = end === "sourceSide" ? "sourceRatio" : "targetRatio";
    delete nextPref[ratioKey];
    if (choice === "auto") {
      delete nextPref[end];
    } else {
      nextPref[end] = choice;
    }
    const nextMap = { ...edgeSideOverridesRef.current };
    if (
      !nextPref.sourceSide &&
      !nextPref.targetSide &&
      nextPref.sourceRatio == null &&
      nextPref.targetRatio == null
    ) {
      delete nextMap[relKey];
    } else {
      nextMap[relKey] = nextPref;
    }
    edgeSideOverridesRef.current = nextMap;
    setEdgeSideOverrides(nextMap);
    writeStoredLayout(resolvedStorageKey, {
      layoutMode,
      positions: { ...positionsRef.current },
      edgeSides: nextMap,
      edgeWaypoints: { ...edgeWaypointsRef.current },
    });
  };

  const handleResetEdgeWaypoint = useCallback(
    (relKey: string) => {
      const nextWaypoints = { ...edgeWaypointsRef.current };
      delete nextWaypoints[relKey];
      edgeWaypointsRef.current = nextWaypoints;
      setEdgeWaypoints(nextWaypoints);

      const currentSidePref = edgeSideOverridesRef.current[relKey];
      let nextSides = edgeSideOverridesRef.current;
      if (currentSidePref && (currentSidePref.sourceRatio != null || currentSidePref.targetRatio != null)) {
        const cleaned: EdgeSidePreference = { ...currentSidePref };
        delete cleaned.sourceRatio;
        delete cleaned.targetRatio;
        nextSides = { ...edgeSideOverridesRef.current };
        if (!cleaned.sourceSide && !cleaned.targetSide) {
          delete nextSides[relKey];
        } else {
          nextSides[relKey] = cleaned;
        }
        edgeSideOverridesRef.current = nextSides;
        setEdgeSideOverrides(nextSides);
      }

      writeStoredLayout(resolvedStorageKey, {
        layoutMode,
        positions: { ...positionsRef.current },
        edgeSides: nextSides,
        edgeWaypoints: nextWaypoints,
      });
    },
    [resolvedStorageKey, layoutMode],
  );

  const saveTableColor = async (tableName: string, color: string | null) => {
    try {
      await onSaveTableAnnotations?.({ tableName, color });
    } catch {
      // No se guardó: el diagrama vuelve a mostrar el color que tiene el modelo.
      setLocalColorOverrides((prev) => {
        const next = { ...prev };
        delete next[tableName];
        return next;
      });
    }
  };

  const applyContrastRule = () => {
    const nextOverrides: Record<string, string | null> = {};
    const pending: string[] = [];
    for (const tbl of tables) {
      nextOverrides[tbl.name] = null;
      if (onTableColorChange) {
        onTableColorChange(tbl.name, null);
      } else if (localColorOverrides[tbl.name] ?? tbl.color) {
        pending.push(tbl.name);
      }
    }
    setLocalColorOverrides(nextOverrides);
    // De una en una: cada cambio publica una versión del modelo y en paralelo chocarían.
    void (async () => {
      for (const tableName of pending) await saveTableColor(tableName, null);
    })();
  };

  const handlePickTableColor = (tableName: string, colorId: string | null) => {
    setLocalColorOverrides((prev) => ({ ...prev, [tableName]: colorId }));
    if (onTableColorChange) {
      onTableColorChange(tableName, colorId);
    } else {
      void saveTableColor(tableName, colorId);
    }
  };

  const handleSaveAnnotationsForTable = async (
    tableName: string,
    payload: { description: string | null; columnComments: Record<string, string | null> },
  ): Promise<boolean> => {
    setLocalTableDescriptions((prev) => ({ ...prev, [tableName]: payload.description }));
    setLocalColumnComments((prev) => ({ ...prev, [tableName]: payload.columnComments }));
    if (!onSaveTableAnnotations) return true;
    try {
      const colorOverride = Object.prototype.hasOwnProperty.call(localColorOverrides, tableName)
        ? localColorOverrides[tableName]
        : undefined;
      await onSaveTableAnnotations({
        tableName,
        description: payload.description,
        color: colorOverride,
        columnComments: payload.columnComments,
      });
      return true;
    } catch {
      return false;
    }
  };

  const handleExportPng = async () => {
    const currentNodes = getNodes();
    const exportNodes: ExportableNode[] = currentNodes.map((n) => {
      const cols = n.data.columns ?? [];
      const h = estimateDiagramNodeHeight(cols.length, Boolean(n.data.description));
      const accent = tableAccentMap.get(n.id) ?? n.data.accent;
      return {
        id: n.id,
        x: n.position.x,
        y: n.position.y,
        width: DIAGRAM_NODE_WIDTH,
        height: h,
        tableName: n.data.tableName,
        description: n.data.description,
        columns: cols,
        accent,
        accentColor: isDark ? accent.strokeDark : accent.strokeLight,
      };
    });
    const nodeById = new Map(exportNodes.map((n) => [n.id, n]));
    const exportEdges: ExportableEdge[] = edges
      .map((edge, idx) => {
        const src = nodeById.get(edge.source);
        const tgt = nodeById.get(edge.target);
        if (!src || !tgt) return null;
        const baseSource =
          edge.data?.sourceRatio != null && edge.data?.sourceSide
            ? resolvePerimeterAnchorPoint(src, edge.data.sourceSide, edge.data.sourceRatio)
            : resolveHandleAnchorPoint(src, edge.sourceHandle, "source");
        const baseTarget =
          edge.data?.targetRatio != null && edge.data?.targetSide
            ? resolvePerimeterAnchorPoint(tgt, edge.data.targetSide, edge.data.targetRatio)
            : resolveHandleAnchorPoint(tgt, edge.targetHandle, "target");
        const sPt =
          edge.data?.sourceRatio == null
            ? applyEdgeEndpointSlotOffset(
                baseSource,
                baseSource.position,
                src,
                edge.data?.sourceSlotOffset ?? 0,
              )
            : baseSource;
        const tPt =
          edge.data?.targetRatio == null
            ? applyEdgeEndpointSlotOffset(
                baseTarget,
                baseTarget.position,
                tgt,
                edge.data?.targetSlotOffset ?? 0,
              )
            : baseTarget;
        return {
          sourceX: sPt.x,
          sourceY: sPt.y,
          targetX: tPt.x,
          targetY: tPt.y,
          sourcePosition: baseSource.position,
          targetPosition: baseTarget.position,
          sourceColor: edge.data?.sourceColor ?? src.accentColor,
          targetColor: edge.data?.targetColor ?? tgt.accentColor,
          labelText: edge.data?.labelText,
          edgeIndex: edge.data?.edgeIndex ?? idx,
          waypoint: edge.data?.waypoint ?? null,
        };
      })
      .filter((e): e is NonNullable<typeof e> => e !== null);

    const ok = await exportDiagramAsPng({
      nodes: exportNodes,
      edges: exportEdges,
      isDark,
      filename: "esquema-er.png",
    });
    if (ok) {
      setExportSaved(true);
      window.setTimeout(() => setExportSaved(false), 2500);
    }
  };

  const selectedTableMeta = useMemo(
    () =>
      selectedTable ? effectiveTables.find((tbl) => tbl.name === selectedTable) ?? null : null,
    [selectedTable, effectiveTables],
  );

  const selectedAccent = selectedTable
    ? tableAccentMap.get(selectedTable) ?? SCHEMA_TABLE_PALETTE[0]!
    : null;

  const selectedRelations = useMemo(() => {
    if (!selectedTable) return [];
    return relationships
      .map((rel, idx) => ({ rel, edgeId: `rel-${idx}-${rel.from}-${rel.to}` }))
      .filter(({ rel }) => {
        const fromTbl = parseRef(rel.from).table;
        const toTbl = parseRef(rel.to).table;
        return fromTbl === selectedTable || toTbl === selectedTable;
      });
  }, [selectedTable, relationships]);

  const selectedEdgeMeta = useMemo(() => {
    if (!selectedEdgeId) return null;
    const matchedIdx = relationships.findIndex(
      (rel, idx) => `rel-${idx}-${rel.from}-${rel.to}` === selectedEdgeId,
    );
    if (matchedIdx === -1) return null;
    const rel = relationships[matchedIdx]!;
    const from = parseRef(rel.from);
    const to = parseRef(rel.to);
    const relKey = makeRelationKey(rel);
    const pref = edgeSideOverrides[relKey];
    const sourceAccent = tableAccentMap.get(from.table) ?? SCHEMA_TABLE_PALETTE[0]!;
    const targetAccent = tableAccentMap.get(to.table) ?? SCHEMA_TABLE_PALETTE[1]!;
    return {
      edgeId: selectedEdgeId,
      relKey,
      fromText: rel.from,
      toText: rel.to,
      sourceColor: isDark ? sourceAccent.strokeDark : sourceAccent.strokeLight,
      targetColor: isDark ? targetAccent.strokeDark : targetAccent.strokeLight,
      sourceSide: (pref?.sourceSide ?? "auto") as EdgeSideChoice,
      targetSide: (pref?.targetSide ?? "auto") as EdgeSideChoice,
      hasCustomWaypoint: Boolean(
        edgeWaypoints[relKey] || pref?.sourceRatio != null || pref?.targetRatio != null,
      ),
    };
  }, [selectedEdgeId, relationships, edgeSideOverrides, edgeWaypoints, tableAccentMap, isDark]);

  const sideOptions: Array<{
    value: EdgeSideChoice;
    label: string;
    Icon: typeof ArrowUp | null;
  }> = [
    { value: "auto", label: t("chat.diagramEdgeSideAuto"), Icon: null },
    { value: "top", label: t("chat.diagramEdgeSideTop"), Icon: ArrowUp },
    { value: "bottom", label: t("chat.diagramEdgeSideBottom"), Icon: ArrowDown },
    { value: "left", label: t("chat.diagramEdgeSideLeft"), Icon: ArrowLeft },
    { value: "right", label: t("chat.diagramEdgeSideRight"), Icon: ArrowRight },
  ];

  const selectedTableHasConflict =
    selectedTable !== null &&
    colorConflicts.some((c) => c.tableA === selectedTable || c.tableB === selectedTable);

  return (
    <div data-theme={resolvedTheme} className="relative flex h-full w-full overflow-hidden bg-background">
      <div className="relative min-w-0 flex-1">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodesChange={handleNodesChange}
          onNodeDragStop={handleNodeDragStop}
          onEdgesChange={onEdgesChange}
          onNodeClick={(_event, node) => {
            setSelectedEdgeId(null);
            setSelectedColumn(null);
            setSelectedTable((prev) => (prev === node.id ? null : node.id));
          }}
          onEdgeClick={(_event, edge) => handleSelectEdge(edge.id)}
          onPaneClick={() => {
            setSelectedTable(null);
            setSelectedColumn(null);
            setSelectedEdgeId(null);
          }}
          fitView
          fitViewOptions={{ padding: 0.14 }}
          minZoom={0.25}
          maxZoom={1.8}
          proOptions={{ hideAttribution: true }}
        >
          <Background
            variant={BackgroundVariant.Dots}
            gap={20}
            size={1.25}
            color={isDark ? "#334155" : "#CBD5E1"}
          />

          <Controls position="bottom-left" showInteractive className="!shadow-sm" />

          {minimapOpen && (
            <MiniMap
              position="bottom-right"
              pannable
              zoomable
              nodeStrokeWidth={2}
              nodeColor={(node) => {
                const accent = tableAccentMap.get(node.id);
                if (!accent) return isDark ? "#334155" : "#E2E8F0";
                return isDark ? accent.strokeDark : accent.strokeLight;
              }}
              maskColor={isDark ? "rgba(2, 6, 23, 0.72)" : "rgba(248, 250, 252, 0.72)"}
              className="!mb-14 !mr-3 !rounded-lg !border !border-border !bg-card/95 !shadow-md"
            />
          )}

          <Panel position="bottom-right" className="!m-3">
            <button
              type="button"
              onClick={() => setMinimapOpen((prev) => !prev)}
              aria-label={t("chat.diagramMinimapToggle")}
              aria-expanded={minimapOpen}
              title={t("chat.diagramMinimapToggle")}
              className={`inline-flex size-9 items-center justify-center rounded-lg border border-border shadow-sm backdrop-blur-sm transition-colors ${
                minimapOpen
                  ? "bg-[#4F46E5] text-white"
                  : "bg-card/95 text-foreground hover:bg-muted"
              }`}
            >
              <MapIcon className="size-4" aria-hidden />
            </button>
          </Panel>

          {/* Panel superior izquierdo: buscador + selector rápido de tablas + alerta de regla de contraste si aplica */}
          <Panel position="top-left" className="!m-3">
            <div className="flex flex-col gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <div className="flex items-center gap-2 rounded-lg border border-border bg-card/95 px-2.5 py-1.5 shadow-sm backdrop-blur-sm">
                  <Search className="size-3.5 text-muted-foreground" aria-hidden />
                  <input
                    type="text"
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder={t("chat.diagramSearch")}
                    aria-label={t("chat.diagramSearch")}
                    className="w-44 bg-transparent text-xs text-foreground placeholder:text-muted-foreground focus:outline-none sm:w-52"
                  />
                  {search && (
                    <button
                      type="button"
                      onClick={() => setSearch("")}
                      aria-label="Limpiar búsqueda"
                      className="rounded p-0.5 text-muted-foreground hover:bg-muted hover:text-foreground"
                    >
                      <X className="size-3" aria-hidden />
                    </button>
                  )}
                </div>

                <div className="hidden items-center gap-1 rounded-lg border border-border bg-card/95 p-1 shadow-sm backdrop-blur-sm xl:flex">
                  {effectiveTables.map((tbl) => {
                    const accent = tableAccentMap.get(tbl.name) ?? SCHEMA_TABLE_PALETTE[0]!;
                    const dotColor = isDark ? accent.strokeDark : accent.strokeLight;
                    const active = selectedTable === tbl.name;
                    return (
                      <button
                        key={tbl.name}
                        type="button"
                        onClick={() => {
                          setSelectedColumn(null);
                          setSelectedTable((prev) => (prev === tbl.name ? null : tbl.name));
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-mono text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                          active
                            ? "bg-muted text-foreground ring-1 ring-border"
                            : "text-muted-foreground hover:bg-muted/60 hover:text-foreground"
                        }`}
                      >
                        <span
                          className="inline-block size-2 rounded-full"
                          style={{ backgroundColor: dotColor }}
                          aria-hidden
                        />
                        <span>{tbl.name}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {colorConflicts.length > 0 && (
                <div
                  role="status"
                  className="flex flex-wrap items-center gap-2 rounded-lg border border-amber-300 bg-amber-50/95 px-3 py-1.5 text-xs text-amber-900 shadow-sm dark:border-amber-700/80 dark:bg-amber-950/90 dark:text-amber-100"
                >
                  <AlertTriangle className="size-3.5 shrink-0 text-amber-600 dark:text-amber-400" aria-hidden />
                  <span>
                    {t("chat.diagramColorConflict", {
                      count: colorConflicts.length,
                      pairs: colorConflicts
                        .slice(0, 2)
                        .map((c) => `${c.tableA} ↔ ${c.tableB}`)
                        .join(", "),
                    })}
                  </span>
                  <button
                    type="button"
                    onClick={applyContrastRule}
                    className="rounded-md bg-amber-600 px-2 py-0.5 text-[11px] font-semibold text-white transition-colors hover:bg-amber-700 whitespace-nowrap shrink-0"
                  >
                    {t("chat.diagramColorFix")}
                  </button>
                </div>
              )}
            </div>
          </Panel>

          {/* Panel superior derecho: oculto por defecto detrás de un icono */}
          <Panel position="top-right" className="!m-3">
            <div className="flex flex-col items-end gap-2">
              <button
                type="button"
                onClick={() => setToolbarOpen((prev) => !prev)}
                aria-label={t("chat.diagramToolsToggle")}
                aria-expanded={toolbarOpen}
                title={t("chat.diagramToolsToggle")}
                className={`inline-flex size-9 items-center justify-center rounded-lg border border-border shadow-sm backdrop-blur-sm transition-colors ${
                  toolbarOpen
                    ? "bg-[#4F46E5] text-white"
                    : "bg-card/95 text-foreground hover:bg-muted"
                }`}
              >
                <SlidersHorizontal className="size-4" aria-hidden />
              </button>

              {toolbarOpen && (
                <div className="flex flex-wrap items-center justify-end gap-1.5 rounded-lg border border-border bg-card/95 p-1.5 shadow-md backdrop-blur-sm">
                  <button
                    type="button"
                    onClick={() => handleSelectLayout("flow")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      layoutMode === "flow"
                        ? "bg-[#4F46E5] text-white"
                        : "text-muted-foreground hover:bg-muted hover:text-foreground"
                    }`}
                  >
                    <Workflow className="size-3.5" aria-hidden />
                    <span>{t("chat.diagramLayoutFlow")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSelectLayout("grid")}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      layoutMode === "grid"
                        ? "bg-[#4F46E5] text-white"
                        : "text-muted-foreground hover:bg-muted hover:text-foreground"
                    }`}
                  >
                    <LayoutGrid className="size-3.5" aria-hidden />
                    <span>{t("chat.diagramLayoutGrid")}</span>
                  </button>

                  <span className="mx-0.5 h-4 w-px bg-border" aria-hidden />

                  <button
                    type="button"
                    onClick={() => setAnimatedEdges((prev) => !prev)}
                    aria-pressed={animatedEdges}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      animatedEdges
                        ? "bg-indigo-50 text-[#4F46E5] dark:bg-indigo-950/60 dark:text-cyan-300"
                        : "text-muted-foreground hover:bg-muted hover:text-foreground"
                    }`}
                  >
                    <Sparkles className="size-3.5" aria-hidden />
                    <span>{t("chat.diagramAnimated")}</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleResetLayout}
                    title={t("chat.diagramReset")}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
                  >
                    <RotateCcw className="size-3.5" aria-hidden />
                    <span>{t("chat.diagramReset")}</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => void fitView({ padding: 0.14, duration: 250 })}
                    title={t("chat.diagramFit")}
                    className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted hover:text-foreground whitespace-nowrap shrink-0"
                  >
                    <Maximize2 className="size-3.5" aria-hidden />
                    <span>{t("chat.diagramFit")}</span>
                  </button>

                  <span className="mx-0.5 h-4 w-px bg-border" aria-hidden />

                  <button
                    type="button"
                    onClick={() => void handleExportPng()}
                    title={t("chat.diagramExportPng")}
                    className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-emerald-700 whitespace-nowrap shrink-0"
                  >
                    {exportSaved ? (
                      <>
                        <Check className="size-3.5" aria-hidden />
                        <span>{t("chat.diagramExportSuccess")}</span>
                      </>
                    ) : (
                      <>
                        <Download className="size-3.5" aria-hidden />
                        <span>{t("chat.diagramExportPng")}</span>
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          </Panel>

          {/* Barra inferior: solo conexión seleccionada (salida/entrada 4 lados) o guía breve */}
          <Panel position="bottom-center" className="!mb-3">
            {selectedEdgeMeta ? (
              <div className="flex flex-wrap items-center gap-3 rounded-xl border border-border bg-card/95 px-4 py-2 shadow-md backdrop-blur-sm">
                <div className="flex items-center gap-2">
                  <span
                    className="inline-block size-2.5 rounded-full"
                    style={{ backgroundColor: selectedEdgeMeta.sourceColor }}
                    aria-hidden
                  />
                  <span className="font-mono text-xs font-semibold text-foreground">
                    {selectedEdgeMeta.fromText} → {selectedEdgeMeta.toText}
                  </span>
                  <span
                    className="inline-block size-2.5 rounded-full"
                    style={{ backgroundColor: selectedEdgeMeta.targetColor }}
                    aria-hidden
                  />
                </div>

                <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />

                <div className="flex items-center gap-1">
                  <span className="mr-1 text-[11px] font-medium text-muted-foreground">
                    {t("chat.diagramEdgeFrom")}:
                  </span>
                  {sideOptions.map(({ value, label, Icon }) => {
                    const active = selectedEdgeMeta.sourceSide === value;
                    return (
                      <button
                        key={`src-${value}`}
                        type="button"
                        aria-label={`${t("chat.diagramEdgeFrom")}: ${label}`}
                        aria-pressed={active}
                        title={label}
                        onClick={() =>
                          handleUpdateEdgeSide(selectedEdgeMeta.relKey, "sourceSide", value)
                        }
                        className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                          active
                            ? "bg-[#4F46E5] text-white"
                            : "text-muted-foreground hover:bg-muted hover:text-foreground"
                        }`}
                      >
                        {Icon && <Icon className="size-3" aria-hidden />}
                        <span>{value === "auto" ? label : ""}</span>
                        {value !== "auto" && <span className="hidden md:inline">{label}</span>}
                      </button>
                    );
                  })}
                </div>

                <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />

                <div className="flex items-center gap-1">
                  <span className="mr-1 text-[11px] font-medium text-muted-foreground">
                    {t("chat.diagramEdgeTo")}:
                  </span>
                  {sideOptions.map(({ value, label, Icon }) => {
                    const active = selectedEdgeMeta.targetSide === value;
                    return (
                      <button
                        key={`tgt-${value}`}
                        type="button"
                        aria-label={`${t("chat.diagramEdgeTo")}: ${label}`}
                        aria-pressed={active}
                        title={label}
                        onClick={() =>
                          handleUpdateEdgeSide(selectedEdgeMeta.relKey, "targetSide", value)
                        }
                        className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                          active
                            ? "bg-[#4F46E5] text-white"
                            : "text-muted-foreground hover:bg-muted hover:text-foreground"
                        }`}
                      >
                        {Icon && <Icon className="size-3" aria-hidden />}
                        <span>{value === "auto" ? label : ""}</span>
                        {value !== "auto" && <span className="hidden md:inline">{label}</span>}
                      </button>
                    );
                  })}
                </div>

                {selectedEdgeMeta.hasCustomWaypoint && (
                  <>
                    <span className="hidden h-4 w-px bg-border sm:inline-block" aria-hidden />
                    <button
                      type="button"
                      onClick={() => handleResetEdgeWaypoint(selectedEdgeMeta.relKey)}
                      className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-muted whitespace-nowrap shrink-0"
                    >
                      <RotateCcw className="size-3" aria-hidden />
                      <span>{t("chat.diagramEdgeResetPath")}</span>
                    </button>
                  </>
                )}

                <span className="hidden text-[11px] text-muted-foreground xl:inline">
                  {t("chat.diagramEdgeMoveHint")}
                </span>

                <button
                  type="button"
                  onClick={() => setSelectedEdgeId(null)}
                  aria-label="Cerrar selector de conexión"
                  className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
                >
                  <X className="size-3.5" aria-hidden />
                </button>
              </div>
            ) : (
              <div className="hidden items-center gap-2 rounded-lg border border-border/70 bg-card/85 px-3 py-1 text-[11px] text-muted-foreground shadow-2xs backdrop-blur-sm md:flex">
                <span>{t("chat.diagramFlowLegend")}</span>
                <span aria-hidden>·</span>
                <span>{t("chat.diagramSelectHint")}</span>
              </div>
            )}
          </Panel>
        </ReactFlow>
      </div>

      {selectedTableMeta && selectedAccent && (
        <TableSideInspector
          key={selectedTableMeta.name}
          table={selectedTableMeta}
          accent={selectedAccent}
          isDark={isDark}
          locale={locale}
          hasColorConflict={selectedTableHasConflict}
          activeColumn={selectedColumn}
          relations={selectedRelations}
          onClose={() => {
            setSelectedTable(null);
            setSelectedColumn(null);
          }}
          onSelectColumn={(colName) => setSelectedColumn(colName)}
          onPickColor={(colorId) => handlePickTableColor(selectedTableMeta.name, colorId)}
          onSelectRelation={(edgeId) => handleSelectEdge(edgeId)}
          onSaveAnnotations={(payload) =>
            handleSaveAnnotationsForTable(selectedTableMeta.name, payload)
          }
          onAskTable={onAskTable}
        />
      )}
    </div>
  );
}

export function SchemaFlowDiagram(props: SchemaFlowProps) {
  const resolvedStorageKey = useMemo(
    () => resolveDiagramStorageKey(props.storageKey, props.tables),
    [props.storageKey, props.tables],
  );

  return (
    <ReactFlowProvider>
      <SchemaFlowInner
        key={resolvedStorageKey}
        {...props}
        resolvedStorageKey={resolvedStorageKey}
      />
    </ReactFlowProvider>
  );
}
