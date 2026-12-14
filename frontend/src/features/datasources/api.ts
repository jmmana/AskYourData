import { apiFetch } from "@/features/auth/api";

export type Dialect = "sqlite" | "postgres" | "mysql" | "tsql" | "oracle" | "snowflake" | "bigquery";
export type Privacy = "schema" | "aggregates" | "samples";
export type ErrorKind = "auth" | "network" | "driver_missing" | "unknown";

export interface Datasource {
  id: string;
  name: string;
  dialect: Dialect;
  /** URL con usuario y contraseña ocultos. */
  url: string;
  execute: boolean;
  max_rows: number;
  timeout_seconds: number;
  privacy: Privacy;
  managed_by: "ui" | "config";
  /** Resultado guardado de la última prueba de conexión; `null` si nunca se probó. */
  last_test_ok: boolean | null;
  last_test_at: string | null;
  last_test_error_kind: ErrorKind | null;
}

export interface DatasourceInput {
  /** Al crear es opcional: el backend usa el nombre de la base de la URL. */
  name?: string;
  /** Al crear es opcional: el backend lo deduce del motor de la URL. */
  dialect?: Dialect;
  /** En una edición solo se envía si la persona escribió una URL nueva. */
  url?: string;
  execute: boolean;
  max_rows: number;
  timeout_seconds: number;
  privacy: Privacy;
}

/** Respuesta de crear: la fuente y si su modelo semántico quedó listo para preguntar. */
export interface DatasourceCreated extends Datasource {
  model_ready: boolean;
  /** Por qué no se pudo leer el esquema (sin URL ni credenciales). */
  model_error: string | null;
}

export interface TestResult {
  ok: boolean;
  latency_ms: number | null;
  server_version: string | null;
  error: { kind: ErrorKind; message: string } | null;
}

export class DatasourceApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

const BASE = "/api/v1/datasources";

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await apiFetch(`${BASE}${path}`, {
    ...init,
    headers: init.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as {
      error?: { message?: string };
    } | null;
    throw new DatasourceApiError(
      response.status,
      body?.error?.message ?? "No se pudo completar la operación. Inténtalo de nuevo.",
    );
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function listDatasources(): Promise<Datasource[]> {
  return request<Datasource[]>("");
}

export function createDatasource(input: DatasourceInput): Promise<DatasourceCreated> {
  return request<DatasourceCreated>("", { method: "POST", body: JSON.stringify(input) });
}

/** Vuelve a leer el esquema y publica el modelo si la fuente aún no tiene uno. */
export function retryModel(id: string): Promise<{ version: number; auto_generated: boolean }> {
  return request(`/${id}/semantic/auto`, { method: "POST" });
}

export function updateDatasource(id: string, input: DatasourceInput): Promise<Datasource> {
  return request<Datasource>(`/${id}`, { method: "PATCH", body: JSON.stringify(input) });
}

export function deleteDatasource(id: string): Promise<void> {
  return request<void>(`/${id}`, { method: "DELETE" });
}

export function testDatasource(id: string): Promise<TestResult> {
  return request<TestResult>(`/${id}/test`, { method: "POST" });
}
