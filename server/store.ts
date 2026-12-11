import crypto from "node:crypto";
import { generateVentasDataset, loadDefaultVentasModel } from "./demoData.ts";
import type {
  AuditEntry,
  Datasource,
  EvalRun,
  SemanticModel,
  SemanticVersion,
  StoredApiKey,
  StoredConversation,
  StoredProvider,
  StoredUser,
} from "./types.ts";

const SECRET_KEY =
  process.env.ASKYOURDATA_SECRET_KEY || crypto.randomBytes(32).toString("hex");

export function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString("hex");
  const derived = crypto.scryptSync(password, salt, 64).toString("hex");
  return `${salt}:${derived}`;
}

export function verifyPassword(password: string, storedHash: string): boolean {
  const [salt, expectedHex] = storedHash.split(":");
  if (!salt || !expectedHex) return false;
  const actual = crypto.scryptSync(password, salt, 64);
  const expected = Buffer.from(expectedHex, "hex");
  if (actual.length !== expected.length) return false;
  return crypto.timingSafeEqual(actual, expected);
}

function base64UrlEncode(input: string | Buffer): string {
  return Buffer.from(input).toString("base64url");
}

function base64UrlDecode(input: string): string {
  return Buffer.from(input, "base64url").toString("utf-8");
}

export function createToken(userId: string, kind: "access" | "refresh", ttlSeconds: number): string {
  const now = Math.floor(Date.now() / 1000);
  const header = base64UrlEncode(JSON.stringify({ alg: "HS256", typ: "JWT" }));
  const payload = base64UrlEncode(
    JSON.stringify({
      sub: userId,
      typ: kind,
      iat: now,
      exp: now + ttlSeconds,
      jti: crypto.randomUUID(),
    }),
  );
  const signature = crypto
    .createHmac("sha256", SECRET_KEY)
    .update(`${header}.${payload}`)
    .digest("base64url");
  return `${header}.${payload}.${signature}`;
}

export function verifyToken(token: string, expectedKind: "access" | "refresh"): string | null {
  const parts = token.split(".");
  if (parts.length !== 3) return null;
  const [header, payload, sig] = parts as [string, string, string];
  const expectedSig = crypto
    .createHmac("sha256", SECRET_KEY)
    .update(`${header}.${payload}`)
    .digest("base64url");
  const sigBuf = Buffer.from(sig);
  const expBuf = Buffer.from(expectedSig);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const claims = JSON.parse(base64UrlDecode(payload)) as {
      sub?: string;
      typ?: string;
      exp?: number;
    };
    const now = Math.floor(Date.now() / 1000);
    if (!claims.sub || claims.typ !== expectedKind || !claims.exp || claims.exp < now) {
      return null;
    }
    return claims.sub;
  } catch {
    return null;
  }
}

export function maskSecret(value: string): string {
  if (!value) return "";
  if (value.length <= 4) return "••••";
  return `…${value.slice(-4)}`;
}

export function maskUrl(raw: string): string {
  try {
    const u = new URL(raw);
    if (u.password) u.password = "***";
    if (u.username) u.username = "***";
    return u.toString();
  } catch {
    return raw.replace(/:\/\/([^:@]+):([^@]+)@/, "://***:***@");
  }
}

export interface DiagramItem {
  id: string;
  datasource_id: string;
  name: string;
  tables: string[];
  layout: { positions: Record<string, { x: number; y: number }>; view: Record<string, unknown> };
  created_by: string | null;
  created_at: string;
  updated_at: string;
}

export interface NoteItem {
  id: string;
  datasource_id: string;
  target_kind: "table" | "column" | "relationship";
  target_ref: string;
  text: string;
  created_by: string | null;
  created_at: string;
  updated_at: string;
}

export interface CommentItem {
  id: string;
  datasource_id: string;
  target_kind: "table" | "column" | "relationship";
  target_ref: string;
  parent_id: string | null;
  text: string;
  resolved: boolean;
  resolved_by: string | null;
  resolved_at: string | null;
  created_by: string | null;
  created_at: string;
}

const demoDataset = generateVentasDataset(42, 6000, 300);
const defaultModel = loadDefaultVentasModel();

const ventasDatasourceId = "11111111-1111-4111-8111-111111111111";
const adminUserId = "22222222-2222-4222-8222-222222222222";
const gerenteUserId = "33333333-3333-4333-8333-333333333333";
const mercadeoUserId = "44444444-4444-4444-8444-444444444444";
const fakeProviderId = "55555555-5555-4555-8555-555555555555";

const adminEmail = (process.env.ASKYOURDATA_ADMIN_EMAIL || "admin@askyourdata.local")
  .trim()
  .toLowerCase();
const adminPassword = process.env.ASKYOURDATA_ADMIN_PASSWORD || "askyourdata";

const nowIso = new Date().toISOString();

const initialUsers: StoredUser[] = [
  {
    id: adminUserId,
    email: adminEmail,
    is_admin: true,
    passwordHash: hashPassword(adminPassword),
    grants: [],
  },
  {
    id: gerenteUserId,
    email: "gerente.bogota@askyourdata.local",
    is_admin: false,
    passwordHash: hashPassword("demo1234"),
    grants: [
      {
        datasource_id: ventasDatasourceId,
        role: "gerente_sucursal",
        attributes: { sucursales: [1, 2, 3] },
      },
    ],
  },
  {
    id: mercadeoUserId,
    email: "mercadeo@askyourdata.local",
    is_admin: false,
    passwordHash: hashPassword("demo1234"),
    grants: [
      {
        datasource_id: ventasDatasourceId,
        role: "mercadeo",
        attributes: {},
      },
    ],
  },
];

const initialDatasources: Datasource[] = [
  {
    id: ventasDatasourceId,
    name: "Ventas (demo)",
    dialect: "sqlite",
    url: "sqlite:///demo/ventas.db",
    execute: true,
    max_rows: 1000,
    timeout_seconds: 30,
    privacy: "aggregates",
    managed_by: "ui",
    last_test_ok: true,
    last_test_at: nowIso,
    last_test_error_kind: null,
  },
];

const initialSemanticVersions = new Map<string, SemanticVersion[]>([
  [
    ventasDatasourceId,
    [
      {
        version: 1,
        created_by: adminUserId,
        created_at: nowIso,
        model: defaultModel,
      },
    ],
  ],
]);

const initialProviders: StoredProvider[] = [
  {
    id: fakeProviderId,
    name: "Demo (simulado)",
    kind: "fake",
    model: "demo-ventas",
    config: {},
    secrets: {},
    params: {},
    tasks: ["planner", "sql", "answer", "suggest"],
    is_default: !process.env.GEMINI_API_KEY,
    managed_by: "ui",
  },
];

if (process.env.GEMINI_API_KEY) {
  initialProviders.push({
    id: "66666666-6666-4666-8666-666666666666",
    name: "Google Gemini",
    kind: "gemini",
    model: "gemini-2.5-flash",
    config: {},
    secrets: { api_key: process.env.GEMINI_API_KEY },
    params: {},
    tasks: ["planner", "sql", "answer", "suggest"],
    is_default: true,
    managed_by: "ui",
  });
}

const initialAudit: AuditEntry[] = [
  {
    id: "77777777-7777-4777-8777-777777777701",
    created_at: new Date(Date.now() - 3_600_000).toISOString(),
    status: "ok",
    error_code: null,
    user_id: adminUserId,
    user_email: adminEmail,
    external_user_id: null,
    api_key_id: null,
    api_key_name: null,
    role: "gerencia_general",
    datasource_id: ventasDatasourceId,
    datasource: "Ventas (demo)",
    semantic_version: 1,
    question: "¿Cuánto vendimos este mes por canal?",
    plan: { metric: "ventas_netas", dimensions: ["facturas.canal"], period: "este mes" },
    origin: "catalog",
    sql_candidate:
      "SELECT canal AS \"facturas.canal\", SUM(total_ventas) AS ventas_netas FROM ventas_diarias WHERE fecha >= '2026-12-01' GROUP BY canal",
    sql_final:
      "SELECT canal AS \"facturas.canal\", SUM(total_ventas) AS ventas_netas FROM ventas_diarias WHERE fecha >= '2026-12-01' GROUP BY canal LIMIT 1000",
    filters_applied: { metric: ["estado = 'PAGADA'"], period: ["fecha >= 2026-12-01"] },
    summary_table: "ventas_diarias",
    row_count: 3,
    provider_kind: "fake",
    model: "demo-ventas",
    tokens_in: 184,
    tokens_out: 62,
    cost_usd: 0,
    elapsed_ms: 42,
  },
  {
    id: "77777777-7777-4777-8777-777777777702",
    created_at: new Date(Date.now() - 1_800_000).toISOString(),
    status: "ok",
    error_code: null,
    user_id: gerenteUserId,
    user_email: "gerente.bogota@askyourdata.local",
    external_user_id: null,
    api_key_id: null,
    api_key_name: null,
    role: "gerente_sucursal",
    datasource_id: ventasDatasourceId,
    datasource: "Ventas (demo)",
    semantic_version: 1,
    question: "Muéstrame el ticket promedio por sucursal este año",
    plan: { metric: "ticket_promedio", dimensions: ["sucursales.nombre"], period: "este año" },
    origin: "catalog",
    sql_candidate:
      "SELECT s.nombre, SUM(f.total) / NULLIF(COUNT(*), 0) AS ticket_promedio FROM facturas f JOIN sucursales s ON s.id = f.sucursal_id WHERE f.estado = 'PAGADA' GROUP BY s.nombre",
    sql_final:
      "SELECT s.nombre, SUM(f.total) / NULLIF(COUNT(*), 0) AS ticket_promedio FROM (SELECT * FROM facturas WHERE sucursal_id IN (1, 2, 3)) f JOIN sucursales s ON s.id = f.sucursal_id WHERE f.estado = 'PAGADA' GROUP BY s.nombre LIMIT 1000",
    filters_applied: {
      metric: ["estado = 'PAGADA'"],
      role: ["facturas: sucursal_id IN (1, 2, 3)"],
    },
    summary_table: null,
    row_count: 3,
    provider_kind: "fake",
    model: "demo-ventas",
    tokens_in: 210,
    tokens_out: 74,
    cost_usd: 0,
    elapsed_ms: 56,
  },
  {
    id: "77777777-7777-4777-8777-777777777703",
    created_at: new Date(Date.now() - 600_000).toISOString(),
    status: "rejected",
    error_code: "hidden_column",
    user_id: mercadeoUserId,
    user_email: "mercadeo@askyourdata.local",
    external_user_id: null,
    api_key_id: null,
    api_key_name: null,
    role: "mercadeo",
    datasource_id: ventasDatasourceId,
    datasource: "Ventas (demo)",
    semantic_version: 1,
    question: "Dame el correo y documento de los clientes top",
    plan: { free_sql: true },
    origin: "llm",
    sql_candidate: "SELECT nombre, documento, email FROM clientes LIMIT 10",
    sql_final: null,
    filters_applied: { role: ["hidden_tables: clientes"] },
    summary_table: null,
    row_count: 0,
    provider_kind: "fake",
    model: "demo-ventas",
    tokens_in: 195,
    tokens_out: 38,
    cost_usd: 0,
    elapsed_ms: 19,
  },
];

export const db = {
  dataset: demoDataset,
  users: initialUsers,
  datasources: initialDatasources,
  semanticVersions: initialSemanticVersions,
  providers: initialProviders,
  conversations: [] as StoredConversation[],
  apiKeys: [] as StoredApiKey[],
  audit: initialAudit,
  evalRuns: [] as EvalRun[],
  diagrams: [] as DiagramItem[],
  notes: [] as NoteItem[],
  comments: [] as CommentItem[],
  activeTurns: new Map<string, { owner: string; cancelled: boolean }>(),
};

export function getCurrentModel(datasourceId: string): SemanticVersion | null {
  const versions = db.semanticVersions.get(datasourceId);
  if (!versions || versions.length === 0) return null;
  return versions[0]!;
}

export function getAllVersions(datasourceId: string): SemanticVersion[] {
  return db.semanticVersions.get(datasourceId) ?? [];
}

export function publishModelVersion(
  datasourceId: string,
  baseVersion: number,
  model: SemanticModel,
  userId: string | null,
): SemanticVersion {
  const versions = db.semanticVersions.get(datasourceId) ?? [];
  const currentVersion = versions[0]?.version ?? 0;
  if (baseVersion !== currentVersion) {
    throw new VersionConflictError(currentVersion);
  }
  const next: SemanticVersion = {
    version: currentVersion + 1,
    created_by: userId,
    created_at: new Date().toISOString(),
    model,
  };
  db.semanticVersions.set(datasourceId, [next, ...versions]);
  return next;
}

export class VersionConflictError extends Error {
  currentVersion: number;
  constructor(currentVersion: number) {
    super("Conflicto de versión");
    this.currentVersion = currentVersion;
  }
}
