import crypto from "node:crypto";
import { Router } from "express";
import { PROVIDER_CATALOG } from "../catalog.ts";
import { apiError, requireAdmin, requireAuth, type AuthenticatedRequest } from "../middleware.ts";
import { db, getCurrentModel, hashPassword, maskSecret } from "../store.ts";
import type { EvalRun, Grant, Scope, StoredApiKey, StoredProvider, Task } from "../types.ts";

export const providersRouter = Router();
export const usersRouter = Router();
export const apiKeysRouter = Router();
export const auditRouter = Router();
export const evalsRouter = Router();

providersRouter.use(requireAuth);
usersRouter.use(requireAuth, requireAdmin);
apiKeysRouter.use(requireAuth, requireAdmin);
auditRouter.use(requireAuth, requireAdmin);
evalsRouter.use(requireAuth, requireAdmin);

function providerOut(p: StoredProvider) {
  const masked: Record<string, string> = {};
  for (const [k, v] of Object.entries(p.secrets)) {
    masked[k] = maskSecret(v);
  }
  return { ...p, secrets: masked };
}

providersRouter.get("/catalog", (_req, res) => {
  return res.json(PROVIDER_CATALOG);
});

providersRouter.get("/", (_req, res) => {
  const sorted = [...db.providers].sort((a, b) => a.name.localeCompare(b.name)).map(providerOut);
  return res.json(sorted);
});

providersRouter.post("/", requireAdmin, (req, res) => {
  const body = (req.body ?? {}) as Partial<StoredProvider>;
  if (!body.name?.trim() || !body.kind || !body.model?.trim()) {
    return apiError(res, 422, "invalid_provider", "Nombre, tipo y modelo son obligatorios.");
  }
  if (db.providers.some((p) => p.name.toLowerCase() === body.name!.trim().toLowerCase())) {
    return apiError(res, 409, "name_taken", "Ya existe un proveedor con ese nombre.");
  }
  if (body.is_default) {
    for (const p of db.providers) p.is_default = false;
  }
  const created: StoredProvider = {
    id: crypto.randomUUID(),
    name: body.name.trim(),
    kind: body.kind,
    model: body.model.trim(),
    config: body.config ?? {},
    secrets: body.secrets ?? {},
    params: body.params ?? {},
    tasks: (body.tasks ?? []) as Task[],
    is_default: Boolean(body.is_default),
    managed_by: "ui",
  };
  db.providers.push(created);
  return res.status(201).json(providerOut(created));
});

providersRouter.post("/test", requireAdmin, (req, res) => {
  const body = (req.body ?? {}) as { kind?: string; model?: string; secrets?: Record<string, string> };
  if (body.kind === "fake" || body.kind === "ollama" || body.secrets?.api_key) {
    return res.json({ ok: true, latency_ms: 45, error_kind: null, message: null });
  }
  return res.json({
    ok: false,
    latency_ms: 15,
    error_kind: "auth",
    message: "Falta la API key o credencial para probar este proveedor.",
  });
});

providersRouter.post("/:id/test", requireAdmin, (req, res) => {
  const p = db.providers.find((item) => item.id === req.params.id);
  if (!p) return apiError(res, 404, "provider_not_found", "Proveedor no encontrado.");
  return res.json({ ok: true, latency_ms: 32, error_kind: null, message: null });
});

providersRouter.get("/:id/models", requireAdmin, (req, res) => {
  const p = db.providers.find((item) => item.id === req.params.id);
  if (!p) return apiError(res, 404, "provider_not_found", "Proveedor no encontrado.");
  const entry = PROVIDER_CATALOG.find((c) => c.kind === p.kind);
  return res.json({
    supported: Boolean(entry?.suggested_models.length),
    models: entry?.suggested_models ?? [p.model],
    error_kind: null,
    message: null,
  });
});

providersRouter.put("/routing", requireAdmin, (req, res) => {
  const body = (req.body ?? {}) as { tasks?: Partial<Record<Task, string>>; fallback?: string[] };
  for (const p of db.providers) {
    if (p.managed_by === "config") continue;
    p.tasks = Object.entries(body.tasks ?? {})
      .filter(([, pid]) => pid === p.id)
      .map(([t]) => t as Task);
    const fbIdx = (body.fallback ?? []).indexOf(p.id);
    if (fbIdx >= 0) p.params = { ...p.params, fallback: fbIdx };
    else {
      const rest = { ...p.params };
      delete rest.fallback;
      p.params = rest;
    }
  }
  return res.json([...db.providers].sort((a, b) => a.name.localeCompare(b.name)).map(providerOut));
});

providersRouter.patch("/:id", requireAdmin, (req, res) => {
  const p = db.providers.find((item) => item.id === req.params.id);
  if (!p) return apiError(res, 404, "provider_not_found", "Proveedor no encontrado.");
  if (p.managed_by === "config") {
    return apiError(res, 409, "managed_by_config", "Este proveedor se define en askyourdata.yaml.");
  }
  const body = (req.body ?? {}) as Partial<StoredProvider>;
  if (body.name?.trim()) p.name = body.name.trim();
  if (body.model?.trim()) p.model = body.model.trim();
  if (body.config) p.config = body.config;
  if (body.secrets) {
    for (const [k, v] of Object.entries(body.secrets)) {
      if (v) p.secrets[k] = v;
    }
  }
  if (body.is_default !== undefined) {
    if (body.is_default) {
      for (const other of db.providers) other.is_default = false;
    }
    p.is_default = body.is_default;
  }
  return res.json(providerOut(p));
});

providersRouter.delete("/:id", requireAdmin, (req, res) => {
  const idx = db.providers.findIndex((item) => item.id === req.params.id);
  if (idx === -1) return apiError(res, 404, "provider_not_found", "Proveedor no encontrado.");
  db.providers.splice(idx, 1);
  return res.status(204).end();
});

// --- Users ---
function userOut(u: (typeof db.users)[number]) {
  return { id: u.id, email: u.email, is_admin: u.is_admin, grants: u.grants };
}

usersRouter.get("/", (_req, res) => {
  return res.json([...db.users].sort((a, b) => a.email.localeCompare(b.email)).map(userOut));
});

usersRouter.post("/", (req, res) => {
  const { email, password, is_admin = false } = (req.body ?? {}) as {
    email?: string;
    password?: string;
    is_admin?: boolean;
  };
  const norm = email?.trim().toLowerCase() ?? "";
  if (!norm.includes("@")) return apiError(res, 422, "invalid_email", "El correo no es válido");
  if (!password || password.length < 8) {
    return apiError(res, 422, "invalid_password", "La contraseña debe tener al menos 8 caracteres");
  }
  if (db.users.some((u) => u.email === norm)) {
    return apiError(res, 409, "email_taken", "Ya existe un usuario con ese correo");
  }
  const created = {
    id: crypto.randomUUID(),
    email: norm,
    is_admin: Boolean(is_admin),
    passwordHash: hashPassword(password),
    grants: [],
  };
  db.users.push(created);
  return res.status(201).json(userOut(created));
});

usersRouter.delete("/:id", (req: AuthenticatedRequest, res) => {
  const idx = db.users.findIndex((u) => u.id === req.params.id);
  if (idx === -1) return apiError(res, 404, "user_not_found", "El usuario no existe");
  const target = db.users[idx]!;
  if (target.id === req.currentUser?.id) {
    return apiError(res, 409, "self_delete", "No puedes eliminar tu propio usuario");
  }
  if (target.is_admin && db.users.filter((u) => u.is_admin).length <= 1) {
    return apiError(res, 409, "last_admin", "Debe quedar al menos un administrador");
  }
  db.users.splice(idx, 1);
  return res.status(204).end();
});

usersRouter.put("/:id/grants", (req, res) => {
  const user = db.users.find((u) => u.id === req.params.id);
  if (!user) return apiError(res, 404, "user_not_found", "El usuario no existe");
  const grants = Array.isArray(req.body?.grants) ? (req.body.grants as Grant[]) : [];
  for (const g of grants) {
    const model = getCurrentModel(g.datasource_id);
    if (!model) return apiError(res, 422, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
    const roleExists = (model.model.security?.roles ?? []).some((r) => r.name === g.role);
    if (!roleExists) return apiError(res, 422, "unknown_role", `El rol «${g.role}» no existe en el modelo`);
  }
  user.grants = grants;
  return res.json(userOut(user));
});

// --- API Keys ---
function apiKeyOut(k: StoredApiKey) {
  return {
    id: k.id,
    name: k.name,
    prefix: k.prefix,
    scopes: k.scopes,
    datasources: k.datasources,
    allowed_roles: k.allowed_roles,
    allowed_origins: k.allowed_origins,
    rate_limit_per_minute: k.rate_limit_per_minute,
    monthly_budget_usd: k.monthly_budget_usd,
    expires_at: k.expires_at,
    last_used_at: k.last_used_at,
    revoked_at: k.revoked_at,
    created_at: k.created_at,
    usage: k.usage,
  };
}

apiKeysRouter.get("/", (_req, res) => {
  return res.json(db.apiKeys.map(apiKeyOut));
});

apiKeysRouter.post("/", (req, res) => {
  const body = (req.body ?? {}) as Partial<StoredApiKey>;
  if (!body.name?.trim() || !Array.isArray(body.scopes) || body.scopes.length === 0) {
    return apiError(res, 422, "validation_error", "Nombre y alcances son obligatorios.");
  }
  const rawSecret = `ayd_live_${crypto.randomBytes(18).toString("hex")}`;
  const created: StoredApiKey = {
    id: crypto.randomUUID(),
    name: body.name.trim(),
    prefix: rawSecret.slice(0, 14),
    secretHash: crypto.createHash("sha256").update(rawSecret).digest("hex"),
    scopes: body.scopes as Scope[],
    datasources: body.datasources ?? [],
    allowed_roles: body.allowed_roles ?? [],
    allowed_origins: body.allowed_origins ?? [],
    rate_limit_per_minute: body.rate_limit_per_minute ?? null,
    monthly_budget_usd: body.monthly_budget_usd ?? null,
    expires_at: body.expires_at ?? null,
    last_used_at: null,
    revoked_at: null,
    created_at: new Date().toISOString(),
    usage: { turns: 0, tokens: 0, cost_usd: 0 },
  };
  db.apiKeys.unshift(created);
  return res.status(201).json({ ...apiKeyOut(created), secret: rawSecret });
});

apiKeysRouter.patch("/:id", (req, res) => {
  const key = db.apiKeys.find((k) => k.id === req.params.id);
  if (!key) return apiError(res, 404, "api_key_not_found", "La API key no existe");
  const body = (req.body ?? {}) as Record<string, unknown>;
  if (typeof body.name === "string" && body.name.trim()) key.name = body.name.trim();
  if (Array.isArray(body.scopes)) key.scopes = body.scopes as Scope[];
  if (Array.isArray(body.datasources)) key.datasources = body.datasources as string[];
  if (Array.isArray(body.allowed_roles)) key.allowed_roles = body.allowed_roles as string[];
  if (Array.isArray(body.allowed_origins)) key.allowed_origins = body.allowed_origins as string[];
  if ("rate_limit_per_minute" in body) key.rate_limit_per_minute = body.rate_limit_per_minute as number | null;
  if ("monthly_budget_usd" in body) key.monthly_budget_usd = body.monthly_budget_usd as number | null;
  if ("expires_at" in body) key.expires_at = body.expires_at as string | null;
  return res.json(apiKeyOut(key));
});

apiKeysRouter.post("/:id/revoke", (req, res) => {
  const key = db.apiKeys.find((k) => k.id === req.params.id);
  if (!key) return apiError(res, 404, "api_key_not_found", "La API key no existe");
  key.revoked_at = new Date().toISOString();
  return res.json(apiKeyOut(key));
});

// --- Audit ---
function filterAudit(query: Record<string, unknown>) {
  return db.audit.filter((e) => {
    if (query.user_id && e.user_id !== query.user_id) return false;
    if (query.external_user_id && e.external_user_id !== query.external_user_id) return false;
    if (query.datasource_id && e.datasource_id !== query.datasource_id) return false;
    if (query.api_key_id && e.api_key_id !== query.api_key_id) return false;
    if (query.status && e.status !== query.status) return false;
    if (typeof query.date_from === "string" && query.date_from && e.created_at.slice(0, 10) < query.date_from) return false;
    if (typeof query.date_to === "string" && query.date_to && e.created_at.slice(0, 10) > query.date_to) return false;
    return true;
  });
}

auditRouter.get("/", (req, res) => {
  const page = Math.max(1, Number(req.query.page) || 1);
  const pageSize = Math.min(200, Math.max(1, Number(req.query.page_size) || 25));
  const filtered = filterAudit(req.query as Record<string, unknown>);
  const start = (page - 1) * pageSize;
  return res.json({
    items: filtered.slice(start, start + pageSize),
    total: filtered.length,
    page,
    page_size: pageSize,
  });
});

auditRouter.get("/export", (req, res) => {
  const filtered = filterAudit(req.query as Record<string, unknown>);
  const header = "id,created_at,status,user_email,role,datasource,question,origin,row_count,elapsed_ms\n";
  const rows = filtered
    .map((e) =>
      [
        e.id,
        e.created_at,
        e.status,
        e.user_email ?? "",
        e.role ?? "",
        e.datasource ?? "",
        `"${(e.question ?? "").replace(/"/g, '""')}"`,
        e.origin,
        e.row_count ?? 0,
        e.elapsed_ms ?? 0,
      ].join(","),
    )
    .join("\n");
  res.setHeader("Content-Type", "text/csv; charset=utf-8");
  res.setHeader("Content-Disposition", 'attachment; filename="auditoria.csv"');
  return res.send(`\uFEFF${header}${rows}`);
});

// --- Evals ---
evalsRouter.get("/runs", (_req, res) => {
  return res.json(db.evalRuns);
});

evalsRouter.get("/runs/:id", (req, res) => {
  const run = db.evalRuns.find((r) => r.id === req.params.id);
  if (!run) return apiError(res, 404, "eval_run_not_found", "La corrida no existe.");
  return res.json(run);
});

evalsRouter.post("/runs", (req, res) => {
  const body = (req.body ?? {}) as { provider_ids?: string[]; max_calls?: number };
  const ids = body.provider_ids ?? [];
  if (ids.length === 0) {
    return apiError(res, 422, "validation_error", "Selecciona al menos un proveedor.");
  }
  const providers = ids
    .map((id) => db.providers.find((p) => p.id === id))
    .filter((p): p is StoredProvider => Boolean(p));
  if (providers.length === 0) {
    return apiError(res, 404, "provider_not_found", "Proveedor no encontrado.");
  }
  const totalCases = 12;
  const run: EvalRun = {
    id: crypto.randomUUID(),
    status: "done",
    created_at: new Date().toISOString(),
    providers: providers.map((p) => ({ id: p.id, name: p.name, kind: p.kind, model: p.model })),
    cases_total: totalCases * providers.length,
    cases_done: totalCases * providers.length,
    error: null,
    report: {
      set: "ventas",
      generado: new Date().toISOString(),
      proveedores: providers.map((p) => ({
        proveedor: p.name,
        kind: p.kind,
        modelo: p.model,
        total: totalCases,
        correctos: p.kind === "fake" ? 11 : 12,
        exactitud: p.kind === "fake" ? 11 / 12 : 1,
        latencia_ms: { p50: p.kind === "fake" ? 28 : 410, p95: p.kind === "fake" ? 54 : 820 },
        tokens: { entrada: 2450, salida: 680 },
        costo_usd: p.kind === "fake" ? 0 : 0.004,
        fallidos:
          p.kind === "fake"
            ? [
                {
                  id: "met-es-anuladas",
                  tags: ["sql_libre", "estado-explicito"],
                  motivo: "El proveedor simulado usó estado = 'PAGADA' en lugar de 'ANULADA'.",
                  sql: "SELECT COUNT(*) FROM facturas WHERE estado = 'PAGADA'",
                  sql_esperado: "SELECT COUNT(*) AS num_facturas FROM facturas WHERE estado = 'ANULADA'",
                  filas: [[185]],
                  aclaracion: null,
                },
              ]
            : [],
      })),
    },
  };
  db.evalRuns.unshift(run);
  return res.status(202).json(run);
});
