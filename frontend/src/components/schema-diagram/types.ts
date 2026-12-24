import type {
  SaveTableAnnotationsInput,
  SemanticRelationshipSummary,
  SemanticTableSummary,
} from "@/features/chat/api";
import type { Target } from "@/features/diagrams/api";
import type { EdgeSide } from "@/lib/diagramLayout";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";

export type EdgeSideChoice = EdgeSide | "auto";
export type EdgeEnd = "source" | "target";

export type TableColumnItem = NonNullable<SemanticTableSummary["columns"]>[number] & {
  isPk: boolean;
  isFk: boolean;
  isLinked: boolean;
};

/** Lo que muestra la tarjeta de una tabla. */
export interface TableCardData {
  name: string;
  description?: string | null;
  columns: TableColumnItem[];
  /** Columnas que esconde al estar recogida; 0 si caben todas. */
  foldable: number;
  expanded: boolean;
  accent: SchemaTableColorTheme;
  accentColor: string;
  dimmed: boolean;
  highlighted: boolean;
  selectedColumn: string | null;
}

/** Lo que muestra la etiqueta de una conexión. */
export interface EdgeLabelData {
  text: string;
  sourceColor: string;
  targetColor: string;
  dimmed: boolean;
  isRelated: boolean;
  isSelected: boolean;
}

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
