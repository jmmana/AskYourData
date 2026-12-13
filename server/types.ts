export type Dialect =
  | "sqlite"
  | "postgres"
  | "mysql"
  | "tsql"
  | "oracle"
  | "snowflake"
  | "bigquery";

export type Privacy = "schema" | "aggregates" | "samples";
export type ErrorKind = "auth" | "network" | "driver_missing" | "unknown";
export type Task = "planner" | "sql" | "answer" | "suggest";
export type Category = "api" | "platform" | "chinese" | "local";
export type FieldType = "text" | "secret" | "url" | "select" | "json";
export type Scope = "chat" | "embed" | "sql:preview" | "semantic:read" | "semantic:write";
export type AuditStatus = "ok" | "rejected" | "error";

export interface AuthUser {
  id: string;
  email: string;
  is_admin: boolean;
}

export interface Grant {
  datasource_id: string;
  role: string;
  attributes: Record<string, string | number | boolean | (string | number)[]>;
}

export interface StoredUser extends AuthUser {
  passwordHash: string;
  grants: Grant[];
}

export interface Datasource {
  id: string;
  name: string;
  dialect: Dialect;
  url: string;
  execute: boolean;
  max_rows: number;
  timeout_seconds: number;
  privacy: Privacy;
  managed_by: "ui" | "config";
  last_test_ok: boolean | null;
  last_test_at: string | null;
  last_test_error_kind: ErrorKind | null;
}

export interface SemanticColumn {
  name: string;
  type?: string | null;
  description?: string | null;
  synonyms?: string[];
  role?: "time" | "measure" | "dimension" | "id" | "other";
  hidden?: boolean;
  sample_values?: (string | number)[];
}

export interface SemanticTable {
  name: string;
  description?: string | null;
  synonyms?: string[];
  primary_key?: string[];
  time_column?: string;
  color?: string | null;
  columns?: SemanticColumn[];
}

export interface SemanticRelationship {
  from: string;
  to: string;
}

export interface SemanticMetric {
  name: string;
  label: string;
  description?: string | null;
  synonyms?: string[];
  table: string;
  expression: string;
  time_column: string;
  filters?: string[];
  dimensions?: string[];
  format?: "currency" | "integer" | "number" | "percent" | null;
  requires_period?: boolean;
  default_period?: string | null;
  additive?: boolean;
}

export interface SummaryTable {
  table: string;
  grain: "day" | "week" | "month" | "quarter" | "year";
  time_column: string;
  includes_current_period?: boolean;
  metrics?: Record<string, string>;
  dimensions?: Record<string, string>;
}

export interface SecurityRole {
  name: string;
  description?: string | null;
  filters?: { table: string; condition: string }[];
  hidden_tables?: string[];
}

export interface SemanticModel {
  version: 1;
  name: string;
  dialect?: string;
  business_context?: string;
  settings?: {
    timezone?: string;
    currency?: string | null;
    locale?: string | null;
    fiscal_year_start_month?: number;
    week_starts_on?: string;
    default_row_limit?: number;
  };
  tables?: SemanticTable[];
  relationships?: SemanticRelationship[];
  metrics?: SemanticMetric[];
  summary_tables?: SummaryTable[];
  security?: {
    default_role?: string | null;
    roles?: SecurityRole[];
  };
  [other: string]: unknown;
}

export interface SemanticVersion {
  version: number;
  created_by: string | null;
  created_at: string;
  model: SemanticModel;
}

export interface CatalogFieldOption {
  value: string;
  label: string;
}

export interface CatalogField {
  name: string;
  label: string;
  type: FieldType;
  required: boolean;
  default: string | null;
  help: string | null;
  options: CatalogFieldOption[];
}

export interface CatalogEntry {
  kind: string;
  label: string;
  category: Category;
  fields: CatalogField[];
  suggested_models: string[];
  docs_url: string;
  notes: string | null;
}

export interface StoredProvider {
  id: string;
  name: string;
  kind: string;
  model: string;
  config: Record<string, unknown>;
  secrets: Record<string, string>;
  params: Record<string, unknown>;
  tasks: Task[];
  is_default: boolean;
  managed_by: "ui" | "config";
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  events: { type: string; data: unknown }[] | null;
  created_at: string;
}

export interface StoredConversation {
  id: string;
  user_id: string | null;
  title: string;
  datasource_id: string;
  created_at: string;
  messages: StoredMessage[];
}

export interface StoredApiKey {
  id: string;
  name: string;
  prefix: string;
  secretHash: string;
  scopes: Scope[];
  datasources: string[];
  allowed_roles: string[];
  allowed_origins: string[];
  rate_limit_per_minute: number | null;
  monthly_budget_usd: number | null;
  expires_at: string | null;
  last_used_at: string | null;
  revoked_at: string | null;
  created_at: string;
  usage: { turns: number; tokens: number; cost_usd: number };
}

export interface AuditEntry {
  id: string;
  created_at: string;
  status: AuditStatus;
  error_code: string | null;
  user_id: string | null;
  user_email: string | null;
  external_user_id: string | null;
  api_key_id: string | null;
  api_key_name: string | null;
  role: string | null;
  datasource_id: string | null;
  datasource: string | null;
  semantic_version: number | null;
  question: string | null;
  plan: Record<string, unknown> | null;
  origin: "catalog" | "llm";
  sql_candidate: string | null;
  sql_final: string | null;
  filters_applied: Record<string, string[]> | null;
  summary_table: string | null;
  row_count: number | null;
  provider_kind: string | null;
  model: string | null;
  tokens_in: number | null;
  tokens_out: number | null;
  cost_usd: number | null;
  elapsed_ms: number | null;
}

export interface EvalRun {
  id: string;
  status: "running" | "done" | "error";
  created_at: string;
  providers: { id: string; name: string; kind: string; model: string }[];
  cases_total: number;
  cases_done: number;
  error: string | null;
  report: {
    set: string;
    generado: string;
    proveedores: {
      proveedor: string;
      kind: string;
      modelo: string;
      total: number;
      correctos: number;
      exactitud: number;
      latencia_ms: { p50: number; p95: number };
      tokens: { entrada: number; salida: number };
      costo_usd: number;
      fallidos: {
        id: string;
        tags: string[];
        motivo: string | null;
        sql: string | null;
        sql_esperado: string | null;
        filas: unknown[][];
        aclaracion: string | null;
      }[];
    }[];
  } | null;
}
