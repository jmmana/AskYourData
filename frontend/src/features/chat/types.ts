// Eventos del stream del turno: docs/FLUJO_CONVERSACIONAL.md#eventos-de-streaming

export type StepStatus = "running" | "done" | "warning" | "error";

export interface TurnStartedData {
  turn_id: string;
  conversation_id: string;
}

export interface StepData {
  id: string;
  label: string;
  status: StepStatus;
  detail?: string;
}

export interface ReasoningData {
  text: string;
}

export interface ClarificationData {
  question: string;
  options: string[];
  slot: string;
}

export interface SqlData {
  sql: string;
  dialect: string;
  origin: "catalog" | "llm";
  summary_table?: string | null;
  filters_applied: string[];
  period?: { label: string; start: string; end_exclusive: string } | null;
  /** Nombre de la métrica del plan; solo cuando el SQL sale del catálogo. */
  metric?: string | null;
  /** La consulta en piezas para dibujarla; falta si el SQL no se pudo leer. */
  diagram?: SqlDiagram | null;
}

export type ColumnUse = "select" | "aggregate" | "join" | "filter" | "group" | "order";

export interface DiagramColumn {
  name: string;
  type?: string | null;
  key?: boolean;
  uses?: ColumnUse[];
  aggregate?: string | null;
  alias?: string | null;
}

export interface DiagramTable {
  /** Alias en la consulta (o el nombre): una tabla unida dos veces son dos cajas. */
  ref: string;
  name: string;
  alias?: string | null;
  columns?: DiagramColumn[];
  /** Columnas visibles de la tabla que la consulta no usa. */
  other_columns?: number;
}

export interface DiagramJoin {
  kind: string;
  left_ref: string;
  left_column?: string | null;
  right_ref: string;
  right_column?: string | null;
  condition: string;
}

export interface SqlDiagram {
  tables: DiagramTable[];
  joins?: DiagramJoin[];
  filters?: string[];
  group_by?: string[];
  order_by?: string[];
  limit?: number | null;
  outputs?: { name: string; expression: string }[];
}

export type ChartPreference = "kpi" | "line" | "bar" | "pie" | "area" | "table";

export interface ResultData {
  columns: string[];
  rows: unknown[][];
  row_count: number;
  truncated: boolean;
  elapsed_ms: number;
  /** El de la métrica; sin él (SQL a la medida) las cifras van como número simple. */
  format?: "currency" | "integer" | "number" | "percent" | null;
  /** Solo si `format` es `currency`. */
  currency?: string | null;
  /** Formato regional del modelo semántico. */
  locale?: string | null;
  preferred_view?: ChartPreference;
  detail_columns?: string[];
  detail_rows?: unknown[][];
  detail_row_count?: number;
}

export interface AnswerDeltaData {
  text: string;
}

export interface AnswerData {
  text: string;
  /** Lo pedido no se hace (cambiar datos, algo ajeno a ellos u oculto). */
  refused?: boolean;
}

export interface AnalysisDeltaData {
  text: string;
}

/** `llm`: lo redactó el modelo; `template`: plantilla local sin modelo. */
export type AnalysisSource = "llm" | "template";

export interface AnalysisData {
  text: string;
  source: AnalysisSource;
}

export interface ErrorData {
  code: string;
  message: string;
  recoverable: boolean;
}

export interface Usage {
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
}

export interface TurnCompletedData {
  usage: Usage;
  elapsed_ms: number;
}

export type TurnEvent =
  | { type: "turn.started"; data: TurnStartedData }
  | { type: "step"; data: StepData }
  | { type: "reasoning"; data: ReasoningData }
  | { type: "clarification"; data: ClarificationData }
  | { type: "sql"; data: SqlData }
  | { type: "result"; data: ResultData }
  | { type: "answer.delta"; data: AnswerDeltaData }
  | { type: "answer"; data: AnswerData }
  | { type: "analysis.delta"; data: AnalysisDeltaData }
  | { type: "analysis"; data: AnalysisData }
  | { type: "error"; data: ErrorData }
  | { type: "turn.completed"; data: TurnCompletedData };

export type TurnEventType = TurnEvent["type"];

export const TURN_EVENT_TYPES: readonly TurnEventType[] = [
  "turn.started",
  "step",
  "reasoning",
  "clarification",
  "sql",
  "result",
  "answer.delta",
  "answer",
  "analysis.delta",
  "analysis",
  "error",
  "turn.completed",
];

export interface ChatRequest {
  conversation_id?: string | null;
  datasource_id: string;
  message: string;
  provider_override?: string | null;
  /** Repite una pregunta guardada, sin IA; el servidor usa su nombre como mensaje. */
  saved_question_id?: string | null;
  view_as?: { role: string; attributes?: Record<string, unknown> } | null;
}
