import crypto from "node:crypto";
import { Router } from "express";
import { apiError, requireAdmin, requireAuth, type AuthenticatedRequest } from "../middleware.ts";
import { buildMetricPreview, checkSql } from "../queryEngine.ts";
import { db, getCurrentModel, maskUrl } from "../store.ts";
import type { Datasource, Dialect, Privacy } from "../types.ts";

export const datasourcesRouter = Router();
datasourcesRouter.use(requireAuth);

function resolveUserAccess(
  user: AuthenticatedRequest["currentUser"],
  datasourceId: string,
  model: ReturnType<typeof getCurrentModel>["model"] | null,
  viewAs?: { role?: string | null; attributes?: Record<string, unknown> } | null,
): { role: string | null; attributes: Record<string, unknown> } {
  if (user?.is_admin && viewAs?.role) {
    return { role: viewAs.role, attributes: viewAs.attributes ?? {} };
  }
  const grant = user?.grants.find((g) => g.datasource_id === datasourceId);
  if (grant) {
    return { role: grant.role, attributes: grant.attributes };
  }
  if (user?.is_admin) {
    return { role: model?.security?.default_role ?? null, attributes: {} };
  }
  return { role: null, attributes: {} };
}

datasourcesRouter.get("/", (_req, res) => {
  const sorted = [...db.datasources].sort((a, b) => a.name.localeCompare(b.name));
  return res.json(sorted);
});

datasourcesRouter.post("/", requireAdmin, (req, res) => {
  const { name, dialect, url, execute = false, max_rows = 1000, timeout_seconds = 30, privacy = "schema" } =
    (req.body ?? {}) as {
      name?: string;
      dialect?: Dialect;
      url?: string;
      execute?: boolean;
      max_rows?: number;
      timeout_seconds?: number;
      privacy?: Privacy;
    };
  if (!name?.trim() || !dialect || !url?.trim()) {
    return apiError(res, 422, "validation_error", "Nombre, dialecto y URL son obligatorios.");
  }
  if (db.datasources.some((d) => d.name.toLowerCase() === name.trim().toLowerCase())) {
    return apiError(res, 409, "name_taken", `Ya existe una fuente de datos llamada «${name.trim()}»`);
  }
  const created: Datasource = {
    id: crypto.randomUUID(),
    name: name.trim(),
    dialect,
    url: maskUrl(url.trim()),
    execute: Boolean(execute),
    max_rows: Number(max_rows) || 1000,
    timeout_seconds: Number(timeout_seconds) || 30,
    privacy,
    managed_by: "ui",
    last_test_ok: null,
    last_test_at: null,
    last_test_error_kind: null,
  };
  db.datasources.push(created);
  return res.status(201).json(created);
});

datasourcesRouter.patch("/:id", requireAdmin, (req, res) => {
  const ds = db.datasources.find((d) => d.id === req.params.id);
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  if (ds.managed_by === "config") {
    return apiError(res, 409, "managed_by_config", "La fuente viene del archivo de configuración: edítala allí");
  }
  const body = (req.body ?? {}) as Record<string, unknown>;
  if (typeof body.name === "string" && body.name.trim()) {
    if (db.datasources.some((d) => d.id !== ds.id && d.name.toLowerCase() === body.name!.toString().trim().toLowerCase())) {
      return apiError(res, 409, "name_taken", `Ya existe una fuente de datos llamada «${body.name}»`);
    }
    ds.name = body.name.trim();
  }
  if (typeof body.dialect === "string") ds.dialect = body.dialect as Dialect;
  if (typeof body.url === "string" && body.url.trim()) ds.url = maskUrl(body.url.trim());
  if (typeof body.execute === "boolean") ds.execute = body.execute;
  if (typeof body.max_rows === "number") ds.max_rows = body.max_rows;
  if (typeof body.timeout_seconds === "number") ds.timeout_seconds = body.timeout_seconds;
  if (typeof body.privacy === "string") ds.privacy = body.privacy as Privacy;
  return res.json(ds);
});

datasourcesRouter.delete("/:id", requireAdmin, (req, res) => {
  const idx = db.datasources.findIndex((d) => d.id === req.params.id);
  if (idx === -1) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  if (db.datasources[idx]!.managed_by === "config") {
    return apiError(res, 409, "managed_by_config", "La fuente viene del archivo de configuración: edítala allí");
  }
  db.datasources.splice(idx, 1);
  return res.status(204).end();
});

datasourcesRouter.post("/:id/test", requireAdmin, (req, res) => {
  const ds = db.datasources.find((d) => d.id === req.params.id);
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const isDemo = ds.dialect === "sqlite" || ds.url.includes("ventas");
  ds.last_test_at = new Date().toISOString();
  if (isDemo) {
    ds.last_test_ok = true;
    ds.last_test_error_kind = null;
    return res.json({
      ok: true,
      latency_ms: 8,
      server_version: "SQLite 3.45.0 (demo Ventas en memoria)",
      error: null,
    });
  }
  ds.last_test_ok = false;
  ds.last_test_error_kind = "network";
  return res.json({
    ok: false,
    latency_ms: 25,
    server_version: null,
    error: {
      kind: "network",
      message: "Las conexiones TCP directas a bases externas no están disponibles en este entorno.",
    },
  });
});

datasourcesRouter.get("/:id/metrics", (req: AuthenticatedRequest, res) => {
  const ds = db.datasources.find((d) => d.id === req.params.id);
  const current = ds ? getCurrentModel(ds.id) : null;
  if (!ds || !current) {
    return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  }
  const { role } = resolveUserAccess(req.currentUser, ds.id, current.model);
  const roleDef = (current.model.security?.roles ?? []).find((r) => r.name === role);
  const hiddenTables = new Set(roleDef?.hidden_tables ?? []);
  const tableByName = new Map((current.model.tables ?? []).map((t) => [t.name, t]));

  const metrics = (current.model.metrics ?? [])
    .filter((m) => !hiddenTables.has(m.table))
    .map((m) => {
      const dims: string[] = [];
      for (const ref of m.dimensions ?? []) {
        const dot = ref.lastIndexOf(".");
        const tblName = dot >= 0 ? ref.slice(0, dot) : "";
        const colName = dot >= 0 ? ref.slice(dot + 1) : ref;
        if (hiddenTables.has(tblName)) continue;
        const tbl = tableByName.get(tblName);
        const col = tbl?.columns?.find((c) => c.name === colName);
        if (!col || col.hidden) continue;
        const label = col.synonyms?.[0] ?? col.name.replace(/_/g, " ");
        if (!dims.includes(label)) dims.push(label);
      }
      return {
        name: m.name,
        label: m.label,
        description: m.description ?? null,
        requires_period: m.requires_period ?? false,
        default_period: m.default_period ?? null,
        dimensions: dims,
      };
    });

  return res.json({ metrics });
});

datasourcesRouter.post("/:id/preview", (req: AuthenticatedRequest, res) => {
  const ds = db.datasources.find((d) => d.id === req.params.id);
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const current = getCurrentModel(ds.id);
  if (!current) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  const body = (req.body ?? {}) as {
    metric?: string;
    period?: string;
    dimensions?: string[];
    filters?: { field: string; op: string; value: unknown }[];
    view_as?: { role?: string | null; attributes?: Record<string, unknown> } | null;
  };
  if (!body.metric) return apiError(res, 422, "invalid_plan", "Debes indicar una métrica.");
  const access = resolveUserAccess(req.currentUser, ds.id, current.model, body.view_as);
  const result = buildMetricPreview(current.model, ds, {
    metric: body.metric,
    period: body.period,
    dimensions: body.dimensions,
    filters: body.filters,
    role: access.role,
    attributes: access.attributes,
  });
  if (!result) return apiError(res, 422, "invalid_plan", `Métrica desconocida: ${body.metric}`);
  return res.json(result);
});

datasourcesRouter.post("/:id/validate-sql", requireAdmin, (req: AuthenticatedRequest, res) => {
  const ds = db.datasources.find((d) => d.id === req.params.id);
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const current = getCurrentModel(ds.id);
  if (!current) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  const body = (req.body ?? {}) as {
    sql?: string;
    view_as?: { role?: string | null; attributes?: Record<string, unknown> } | null;
  };
  if (!body.sql?.trim()) return apiError(res, 422, "invalid_sql", "El SQL no puede estar vacío.");
  const access = resolveUserAccess(req.currentUser, ds.id, current.model, body.view_as);
  const guard = checkSql(body.sql, current.model, access.role, access.attributes);
  return res.json({ ...guard, role: access.role });
});
