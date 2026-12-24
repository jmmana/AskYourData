import type { Edge, Node } from "@xyflow/react";
import type {
  SaveTableAnnotationsInput,
  SemanticRelationshipSummary,
  SemanticTableSummary,
} from "@/features/chat/api";
import type { DiagramNodeRect } from "@/lib/diagramExport";
import type { Target } from "@/features/diagrams/api";
import type { EdgeSide } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";

export type EdgeSideChoice = EdgeSide | "auto";

export interface TableColumnItem {
  name: string;
  type?: string | null;
  role?: string;
  description?: string | null;
  hidden?: boolean;
  isPk: boolean;
  isFk: boolean;
  isLinked: boolean;
}

export interface SchemaNodeData extends Record<string, unknown> {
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

export interface SchemaEdgeData extends Record<string, unknown> {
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

export type SchemaFlowNode = Node<SchemaNodeData, "schemaTable">;
export type SchemaFlowEdge = Edge<SchemaEdgeData, "schemaFlow">;

export interface SchemaFlowProps {
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
  storageKey?: string;
  onAskTable?: (tableName: string) => void;
  onTableColorChange?: (tableName: string, colorId: string | null) => void;
  onSaveTableAnnotations?: (payload: SaveTableAnnotationsInput) => Promise<void> | void;
  /** Avisa qué elemento está elegido; debe ser estable entre dibujados. */
  onSelect?: (target: Target | null) => void;
}

export type PointMap = Record<string, { x: number; y: number }>;
export type Translate = ReturnType<typeof useI18n>["t"];

/** Lo elegido en el diagrama: una tabla (y tal vez su columna) o una conexión. */
export interface DiagramSelection {
  table: string | null;
  column: string | null;
  edgeId: string | null;
}

export interface SelectedEdge {
  edgeId: string;
  relKey: string;
  fromText: string;
  toText: string;
  sourceColor: string;
  targetColor: string;
  sourceSide: EdgeSideChoice;
  targetSide: EdgeSideChoice;
  hasCustomWaypoint: boolean;
}
