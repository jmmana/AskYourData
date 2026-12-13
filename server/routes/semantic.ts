import { Router } from "express";
import * as yaml from "js-yaml";
import multer from "multer";
import { apiError, requireAdmin, requireAuth, type AuthenticatedRequest } from "../middleware.ts";
import { db, getAllVersions, getCurrentModel, publishModelVersion, VersionConflictError } from "../store.ts";
import type { SemanticModel, SemanticTable } from "../types.ts";

export const semanticRouter = Router({ mergeParams: true });
semanticRouter.use(requireAuth, requireAdmin);

const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 5 * 1024 * 1024 } });

function checkDs(id: string) {
  return db.datasources.find((d) => d.id === id) ?? null;
}

semanticRouter.get("/", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const current = getCurrentModel(ds.id);
  if (!current) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  return res.json(current);
});

semanticRouter.put("/", (req: AuthenticatedRequest, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const body = (req.body ?? {}) as { base_version?: number; model?: SemanticModel };
  if (typeof body.base_version !== "number" || !body.model || !body.model.name?.trim()) {
    return apiError(res, 422, "invalid_semantic_model", "El modelo semántico no es válido", {
      errors: [{ path: "name", message: "El nombre del modelo es obligatorio." }],
    });
  }
  try {
    const published = publishModelVersion(
      ds.id,
      body.base_version,
      body.model,
      req.currentUser?.id ?? null,
    );
    return res.json(published);
  } catch (err) {
    if (err instanceof VersionConflictError) {
      return apiError(
        res,
        409,
        "version_conflict",
        "Alguien publicó una versión nueva antes: recarga el modelo y vuelve a intentar",
        { current_version: err.currentVersion },
      );
    }
    throw err;
  }
});

semanticRouter.patch("/annotations", (req: AuthenticatedRequest, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const current = getCurrentModel(ds.id);
  if (!current) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }

  const body = (req.body ?? {}) as {
    tableName?: string;
    description?: string | null;
    color?: string | null;
    columnComments?: Record<string, string | null>;
  };

  if (!body.tableName || typeof body.tableName !== "string") {
    return apiError(res, 422, "validation_error", "tableName es obligatorio.");
  }

  const tables = current.model.tables ?? [];
  const targetIdx = tables.findIndex((t) => t.name === body.tableName);
  if (targetIdx === -1) {
    return apiError(res, 404, "table_not_found", `La tabla ${body.tableName} no existe en el modelo`);
  }

  const prevTable = tables[targetIdx]!;
  const nextTable: SemanticTable = { ...prevTable };

  if (body.description !== undefined) {
    const trimmed = typeof body.description === "string" ? body.description.trim() : "";
    if (trimmed) {
      nextTable.description = trimmed;
    } else {
      delete nextTable.description;
    }
  }

  if (body.color !== undefined) {
    if (typeof body.color === "string" && body.color.trim()) {
      nextTable.color = body.color.trim();
    } else {
      delete nextTable.color;
    }
  }

  if (body.columnComments && typeof body.columnComments === "object") {
    nextTable.columns = (prevTable.columns ?? []).map((col) => {
      if (!Object.prototype.hasOwnProperty.call(body.columnComments, col.name)) {
        return col;
      }
      const rawComment = body.columnComments![col.name];
      const trimmedCol = typeof rawComment === "string" ? rawComment.trim() : "";
      const nextCol = { ...col };
      if (trimmedCol) {
        nextCol.description = trimmedCol;
      } else {
        delete nextCol.description;
      }
      return nextCol;
    });
  }

  const nextModel: SemanticModel = {
    ...current.model,
    tables: tables.map((t, idx) => (idx === targetIdx ? nextTable : t)),
  };

  const published = publishModelVersion(
    ds.id,
    current.version,
    nextModel,
    req.currentUser?.id ?? null,
  );
  return res.json(published);
});

semanticRouter.get("/versions", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const list = getAllVersions(ds.id).map((v) => ({
    version: v.version,
    created_by: v.created_by,
    created_at: v.created_at,
  }));
  return res.json(list);
});

semanticRouter.get("/versions/:version", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const ver = Number(req.params.version);
  const row = getAllVersions(ds.id).find((v) => v.version === ver);
  if (!row) return apiError(res, 404, "version_not_found", `No existe la versión ${ver}`);
  return res.json(row);
});

semanticRouter.get("/export", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const row = getCurrentModel(ds.id);
  if (!row) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  const format = req.query.format === "json" ? "json" : "yaml";
  const content =
    format === "json" ? JSON.stringify(row.model, null, 2) : yaml.dump(row.model, { lineWidth: 100 });
  res.setHeader("Content-Type", format === "json" ? "application/json" : "application/yaml");
  res.setHeader(
    "Content-Disposition",
    `attachment; filename="modelo-v${row.version}.${format}"`,
  );
  return res.send(content);
});

semanticRouter.post("/suggest", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const row = getCurrentModel(ds.id);
  if (!row) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  const tablesFilter = Array.isArray(req.body?.tables) ? new Set<string>(req.body.tables) : null;
  const suggestions: { path: string; field: string; value: string | string[]; confidence: number }[] = [];

  for (const tbl of row.model.tables ?? []) {
    if (tablesFilter && !tablesFilter.has(tbl.name)) continue;
    if (!tbl.description?.trim()) {
      suggestions.push({
        path: tbl.name,
        field: "description",
        value: `Registros de ${tbl.name.replace(/_/g, " ")}.`,
        confidence: 0.85,
      });
    }
    for (const col of tbl.columns ?? []) {
      if (!col.description?.trim()) {
        suggestions.push({
          path: `${tbl.name}.${col.name}`,
          field: "description",
          value: `Campo ${col.name.replace(/_/g, " ")} de ${tbl.name}.`,
          confidence: 0.8,
        });
      }
      if (!col.role || col.role === "other") {
        const inferred =
          col.name.endsWith("_id") || col.name === "id"
            ? "id"
            : col.name.includes("fecha") || col.name === "mes"
              ? "time"
              : col.name.includes("total") || col.name.includes("precio") || col.name.includes("cantidad")
                ? "measure"
                : "dimension";
        suggestions.push({
          path: `${tbl.name}.${col.name}`,
          field: "role",
          value: inferred,
          confidence: 0.88,
        });
      }
    }
  }
  return res.json(suggestions.slice(0, 12));
});

semanticRouter.post("/introspect", (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const row = getCurrentModel(ds.id);
  const baseTables: SemanticTable[] = row?.model.tables ?? [
    {
      name: "facturas",
      columns: [
        { name: "id", type: "integer", role: "id" },
        { name: "fecha", type: "date", role: "time" },
        { name: "total", type: "numeric(14,2)", role: "measure" },
      ],
    },
  ];
  return res.json({
    schemas: ["public"],
    tables: baseTables,
    relationships: row?.model.relationships ?? [],
    warnings: [],
  });
});

semanticRouter.post("/import", upload.single("file"), (req, res) => {
  const ds = checkDs(String(req.params.datasourceId));
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  if (!req.file) {
    return apiError(res, 422, "invalid_file", "Adjunta un archivo para previsualizar.");
  }
  const text = req.file.buffer.toString("utf-8");
  const filename = req.file.originalname.toLowerCase();
  const warnings: { path: string; message: string }[] = [];
  let importedTables: SemanticTable[] = [];
  let importedRelationships: { from: string; to: string }[] = [];

  try {
    if (filename.endsWith(".json")) {
      const parsed = JSON.parse(text) as Partial<SemanticModel>;
      importedTables = parsed.tables ?? [];
      importedRelationships = parsed.relationships ?? [];
    } else if (filename.endsWith(".yaml") || filename.endsWith(".yml")) {
      const parsed = yaml.load(text) as Partial<SemanticModel>;
      importedTables = parsed?.tables ?? [];
      importedRelationships = parsed?.relationships ?? [];
    } else if (filename.endsWith(".sql")) {
      const tableMatches = text.matchAll(/CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-zA-Z0-9_]+)\s*\(([\s\S]*?)\);/gi);
      for (const m of tableMatches) {
        const tName = m[1]!;
        const body = m[2]!;
        const cols = body
          .split(",")
          .map((l) => l.trim())
          .filter((l) => l && !/^(PRIMARY|FOREIGN|UNIQUE|CONSTRAINT)\b/i.test(l))
          .map((l) => {
            const parts = l.split(/\s+/);
            return { name: parts[0]!.replace(/["`]/g, ""), type: parts[1] ?? "text", role: "dimension" as const };
          });
        importedTables.push({ name: tName, columns: cols });
      }
    } else if (filename.endsWith(".csv")) {
      const lines = text.split(/\r?\n/).filter(Boolean);
      const map = new Map<string, SemanticTable>();
      for (let i = 1; i < lines.length; i++) {
        const [tbl, col, type, desc] = lines[i]!.split(",").map((s) => s.trim());
        if (!tbl || !col) continue;
        let entry = map.get(tbl);
        if (!entry) {
          entry = { name: tbl, columns: [] };
          map.set(tbl, entry);
        }
        entry.columns!.push({ name: col, type: type || "text", description: desc || undefined });
      }
      importedTables = [...map.values()];
    } else {
      return apiError(res, 422, "unsupported_format", "Formato no soportado: usa .sql, .csv, .yaml, .yml o .json");
    }
  } catch {
    return apiError(res, 422, "invalid_file", "No se pudo interpretar el archivo subido.");
  }

  const existing = getCurrentModel(ds.id)?.model ?? { version: 1 as const, name: ds.name, tables: [] };
  const existingTables = new Map((existing.tables ?? []).map((t) => [t.name, t]));
  const added: { path: string; kind: string }[] = [];
  const changed: { path: string; field: string; before: unknown; after: unknown }[] = [];
  const missing: { path: string; kind: string }[] = [];

  for (const t of importedTables) {
    const prev = existingTables.get(t.name);
    if (!prev) {
      added.push({ path: t.name, kind: "table" });
    } else {
      const prevCols = new Set((prev.columns ?? []).map((c) => c.name));
      for (const c of t.columns ?? []) {
        if (!prevCols.has(c.name)) added.push({ path: `${t.name}.${c.name}`, kind: "column" });
      }
    }
  }
  const importedNames = new Set(importedTables.map((t) => t.name));
  for (const prev of existing.tables ?? []) {
    if (!importedNames.has(prev.name)) missing.push({ path: prev.name, kind: "table" });
  }

  const merged: SemanticModel = {
    ...existing,
    tables: importedTables.length > 0 ? importedTables : existing.tables,
    relationships: importedRelationships.length > 0 ? importedRelationships : existing.relationships,
  };

  return res.json({
    model: merged,
    diff: { added, changed, missing, suggestions: [] },
    warnings,
  });
});
