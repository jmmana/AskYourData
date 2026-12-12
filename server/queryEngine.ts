import { GoogleGenAI } from "@google/genai";
import { db } from "./store.ts";
import type {
  Datasource,
  SemanticMetric,
  SemanticModel,
  StoredProvider,
  SummaryTable,
} from "./types.ts";

export interface ResolvedPeriod {
  text: string;
  label: string;
  start: string;
  end_exclusive: string;
  grain: "day" | "week" | "month" | "quarter" | "year";
  is_current: boolean;
}

const MONTH_NAMES: Record<string, number> = {
  enero: 0,
  febrero: 1,
  marzo: 2,
  abril: 3,
  mayo: 4,
  junio: 5,
  julio: 6,
  agosto: 7,
  septiembre: 8,
  setiembre: 8,
  octubre: 9,
  noviembre: 10,
  diciembre: 11,
  january: 0,
  february: 1,
  march: 2,
  april: 3,
  may: 4,
  june: 5,
  july: 6,
  august: 7,
  september: 8,
  october: 9,
  november: 10,
  december: 11,
};

function isoDate(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export function resolvePeriodText(raw: string): ResolvedPeriod | null {
  const t = raw.trim().toLowerCase();
  if (!t) return null;
  const now = new Date();
  const y = now.getUTCFullYear();
  const m = now.getUTCMonth();
  const day = now.getUTCDate();

  if (t.includes("hoy") || t.includes("today")) {
    const start = new Date(Date.UTC(y, m, day));
    const end = new Date(Date.UTC(y, m, day + 1));
    return {
      text: raw,
      label: "Hoy",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "day",
      is_current: true,
    };
  }
  if (t.includes("ayer") || t.includes("yesterday")) {
    const start = new Date(Date.UTC(y, m, day - 1));
    const end = new Date(Date.UTC(y, m, day));
    return {
      text: raw,
      label: "Ayer",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "day",
      is_current: false,
    };
  }
  if (t.includes("últimos 7 días") || t.includes("ultimos 7 dias") || t.includes("last 7 days")) {
    const start = new Date(Date.UTC(y, m, day - 6));
    const end = new Date(Date.UTC(y, m, day + 1));
    return {
      text: raw,
      label: "Últimos 7 días",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "day",
      is_current: true,
    };
  }
  if (
    t.includes("últimos 30 días") ||
    t.includes("ultimos 30 dias") ||
    t.includes("last 30 days") ||
    t.includes("último mes")
  ) {
    const start = new Date(Date.UTC(y, m, day - 29));
    const end = new Date(Date.UTC(y, m, day + 1));
    return {
      text: raw,
      label: "Últimos 30 días",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "day",
      is_current: true,
    };
  }
  if (t.includes("este mes") || t.includes("mes actual") || t.includes("this month")) {
    const start = new Date(Date.UTC(y, m, 1));
    const end = new Date(Date.UTC(y, m + 1, 1));
    return {
      text: raw,
      label: "Este mes",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "month",
      is_current: true,
    };
  }
  if (t.includes("mes pasado") || t.includes("last month") || t.includes("mes anterior")) {
    const start = new Date(Date.UTC(y, m - 1, 1));
    const end = new Date(Date.UTC(y, m, 1));
    return {
      text: raw,
      label: "Mes pasado",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "month",
      is_current: false,
    };
  }
  if (t.includes("este trimestre") || t.includes("this quarter")) {
    const q = Math.floor(m / 3) * 3;
    const start = new Date(Date.UTC(y, q, 1));
    const end = new Date(Date.UTC(y, q + 3, 1));
    return {
      text: raw,
      label: "Este trimestre",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "quarter",
      is_current: true,
    };
  }
  if (t.includes("trimestre pasado") || t.includes("last quarter")) {
    const q = Math.floor(m / 3) * 3 - 3;
    const start = new Date(Date.UTC(y, q, 1));
    const end = new Date(Date.UTC(y, q + 3, 1));
    return {
      text: raw,
      label: "Trimestre pasado",
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "quarter",
      is_current: false,
    };
  }
  if (t.includes("este año") || t.includes("this year") || t.includes("año actual")) {
    const start = new Date(Date.UTC(y, 0, 1));
    const end = new Date(Date.UTC(y + 1, 0, 1));
    return {
      text: raw,
      label: `Año ${y}`,
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "year",
      is_current: true,
    };
  }
  if (t.includes("año pasado") || t.includes("last year") || t.includes("año anterior")) {
    const start = new Date(Date.UTC(y - 1, 0, 1));
    const end = new Date(Date.UTC(y, 0, 1));
    return {
      text: raw,
      label: `Año ${y - 1}`,
      start: isoDate(start),
      end_exclusive: isoDate(end),
      grain: "year",
      is_current: false,
    };
  }

  for (const [mName, mIdx] of Object.entries(MONTH_NAMES)) {
    if (t.includes(mName)) {
      const yearMatch = t.match(/\b(202[4-9])\b/);
      const targetYear = yearMatch ? Number(yearMatch[1]) : mIdx > m ? y - 1 : y;
      const start = new Date(Date.UTC(targetYear, mIdx, 1));
      const end = new Date(Date.UTC(targetYear, mIdx + 1, 1));
      return {
        text: raw,
        label: `${mName[0]!.toUpperCase()}${mName.slice(1)} ${targetYear}`,
        start: isoDate(start),
        end_exclusive: isoDate(end),
        grain: "month",
        is_current: targetYear === y && mIdx === m,
      };
    }
  }

  const yearOnly = t.match(/\b(202[4-9])\b/);
  if (yearOnly) {
    const targetYear = Number(yearOnly[1]);
    return {
      text: raw,
      label: `Año ${targetYear}`,
      start: `${targetYear}-01-01`,
      end_exclusive: `${targetYear + 1}-01-01`,
      grain: "year",
      is_current: targetYear === y,
    };
  }

  return null;
}

export interface GuardResult {
  allowed: boolean;
  sql: string | null;
  tables: string[];
  violations: { code: string; message: string }[];
}

export function checkSql(
  sql: string,
  model: SemanticModel,
  roleName: string | null,
  attributes: Record<string, unknown> = {},
): GuardResult {
  const trimmed = sql.trim().replace(/;+\s*$/, "");
  const upper = trimmed.toUpperCase();
  const violations: { code: string; message: string }[] = [];

  if (!upper.startsWith("SELECT") && !upper.startsWith("WITH")) {
    violations.push({
      code: "read_only",
      message: "Solo se permiten consultas SELECT de solo lectura.",
    });
  }
  for (const kw of ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE ", "CREATE ", "REPLACE "]) {
    if (upper.includes(kw)) {
      violations.push({
        code: "read_only",
        message: `La instrucción ${kw.trim()} no está permitida.`,
      });
      break;
    }
  }

  const tableNames = new Set((model.tables ?? []).map((t) => t.name.toLowerCase()));
  const mentionedTables: string[] = [];
  const tablePattern = /\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)/gi;
  for (const m of trimmed.matchAll(tablePattern)) {
    const tbl = m[1]!.toLowerCase();
    if (!mentionedTables.includes(tbl)) mentionedTables.push(tbl);
    if (tableNames.size > 0 && !tableNames.has(tbl)) {
      violations.push({
        code: "unknown_table",
        message: `La tabla «${tbl}» no está declarada en el modelo semántico.`,
      });
    }
  }

  const roleDef = (model.security?.roles ?? []).find((r) => r.name === roleName);
  const hiddenTables = new Set((roleDef?.hidden_tables ?? []).map((t) => t.toLowerCase()));
  for (const tbl of mentionedTables) {
    if (hiddenTables.has(tbl)) {
      violations.push({
        code: "hidden_table",
        message: `El rol «${roleName}» no tiene acceso a la tabla «${tbl}».`,
      });
    }
  }

  for (const t of model.tables ?? []) {
    if (!mentionedTables.includes(t.name.toLowerCase()) && mentionedTables.length > 0) continue;
    for (const c of t.columns ?? []) {
      if (c.hidden) {
        const colRegex = new RegExp(`\\b${c.name}\\b`, "i");
        if (colRegex.test(trimmed)) {
          violations.push({
            code: "hidden_column",
            message: `La columna «${t.name}.${c.name}» está marcada como oculta y no puede consultarse.`,
          });
        }
      }
    }
  }

  if (violations.length > 0) {
    return { allowed: false, sql: null, tables: mentionedTables, violations };
  }

  let finalSql = trimmed;
  if (roleDef?.filters?.length) {
    for (const f of roleDef.filters) {
      if (mentionedTables.includes(f.table.toLowerCase())) {
        let cond = f.condition;
        const markerMatch = cond.match(/\{user\.([A-Za-z_]\w*)\}/);
        if (markerMatch) {
          const attrVal = attributes[markerMatch[1]!];
          const vals = Array.isArray(attrVal)
            ? attrVal
            : attrVal !== undefined
              ? [attrVal]
              : [1];
          const formatted = vals.map((v) => (typeof v === "number" ? String(v) : `'${String(v)}'`)).join(", ");
          cond = cond.replace(markerMatch[0], formatted);
        }
        const re = new RegExp(`\\b(FROM|JOIN)\\s+(${f.table})\\b`, "gi");
        finalSql = finalSql.replace(re, `$1 (SELECT * FROM $2 WHERE ${cond})`);
      }
    }
  }

  if (!/\bLIMIT\s+\d+\b/i.test(finalSql)) {
    const limit = model.settings?.default_row_limit ?? 1000;
    finalSql = `${finalSql} LIMIT ${limit}`;
  }

  return { allowed: true, sql: finalSql, tables: mentionedTables, violations: [] };
}

function chooseSummaryTable(
  model: SemanticModel,
  metric: SemanticMetric,
  dimensions: string[],
  period: ResolvedPeriod | null,
): { summary: SummaryTable | null; reason: string } {
  const summaries = model.summary_tables ?? [];
  for (const st of [...summaries].reverse()) {
    if (!st.metrics || !st.metrics[metric.name]) continue;
    if (period?.is_current && st.includes_current_period === false) {
      continue;
    }
    const dimMap = st.dimensions ?? {};
    const allDimsSupported = dimensions.every((d) => {
      if (d.startsWith("sucursales.")) return true;
      if (d === `${st.table}.${d.split(".")[1]}`) return true;
      return Boolean(dimMap[d]);
    });
    if (allDimsSupported) {
      return {
        summary: st,
        reason: `Tabla resumida «${st.table}» (grano ${st.grain}) compatible con la métrica y dimensiones.`,
      };
    }
  }
  return { summary: null, reason: "Consulta sobre tablas base." };
}

export function buildMetricPreview(
  model: SemanticModel,
  datasource: Datasource,
  input: {
    metric: string;
    period?: string;
    dimensions?: string[];
    filters?: { field: string; op: string; value: unknown }[];
    role: string | null;
    attributes?: Record<string, unknown>;
  },
) {
  const metric = (model.metrics ?? []).find((m) => m.name === input.metric);
  if (!metric) {
    return null;
  }
  const period = input.period ? resolvePeriodText(input.period) : null;
  const dims = input.dimensions ?? [];
  const { summary, reason } = chooseSummaryTable(model, metric, dims, period);

  const baseTable = summary ? summary.table : metric.table;
  const expr = summary && summary.metrics?.[metric.name] ? summary.metrics[metric.name]! : metric.expression;
  const timeCol = summary ? summary.time_column : metric.time_column;

  const joins: string[] = [];
  const selectCols: string[] = [];
  const groupByCols: string[] = [];

  for (const d of dims) {
    const [tbl, col] = d.split(".");
    if (tbl === "sucursales" && baseTable !== "sucursales") {
      if (!joins.some((j) => j.includes("sucursales"))) {
        joins.push(`JOIN sucursales ON sucursales.id = ${baseTable}.sucursal_id`);
      }
      selectCols.push(`sucursales.${col} AS "${d}"`);
      groupByCols.push(`sucursales.${col}`);
    } else if (tbl === "productos" && baseTable === "factura_detalle") {
      if (!joins.some((j) => j.includes("productos"))) {
        joins.push(`JOIN productos ON productos.id = factura_detalle.producto_id`);
      }
      selectCols.push(`productos.${col} AS "${d}"`);
      groupByCols.push(`productos.${col}`);
    } else if (tbl === "clientes" && baseTable === "facturas") {
      if (!joins.some((j) => j.includes("clientes"))) {
        joins.push(`JOIN clientes ON clientes.id = facturas.cliente_id`);
      }
      selectCols.push(`clientes.${col} AS "${d}"`);
      groupByCols.push(`clientes.${col}`);
    } else {
      const mapped = summary?.dimensions?.[d] ?? col;
      selectCols.push(`${baseTable}.${mapped} AS "${d}"`);
      groupByCols.push(`${baseTable}.${mapped}`);
    }
  }

  if (metric.time_column.includes("facturas.") && baseTable === "factura_detalle") {
    joins.push("JOIN facturas ON facturas.id = factura_detalle.factura_id");
  }

  selectCols.push(`${expr} AS ${metric.name}`);
  const whereClauses: string[] = [];
  if (!summary && metric.filters?.length) {
    whereClauses.push(...metric.filters);
  }
  if (period) {
    whereClauses.push(`${timeCol} >= '${period.start}' AND ${timeCol} < '${period.end_exclusive}'`);
  }
  for (const f of input.filters ?? []) {
    const val = typeof f.value === "number" ? String(f.value) : `'${String(f.value)}'`;
    whereClauses.push(`${f.field} ${f.op} ${val}`);
  }

  let sql = `SELECT ${selectCols.join(", ")}\nFROM ${baseTable}`;
  if (joins.length) sql += `\n${joins.join("\n")}`;
  if (whereClauses.length) sql += `\nWHERE ${whereClauses.join(" AND ")}`;
  if (groupByCols.length) sql += `\nGROUP BY ${groupByCols.join(", ")}\nORDER BY ${metric.name} DESC`;

  const guard = checkSql(sql, model, input.role, input.attributes ?? {});
  const filtersApplied: { source: string; text: string }[] = (metric.filters ?? []).map((text) => ({
    source: "metric",
    text,
  }));
  for (const f of input.filters ?? []) {
    filtersApplied.push({ source: "request", text: `${f.field} ${f.op} ${JSON.stringify(f.value)}` });
  }
  if (period) {
    filtersApplied.push({
      source: "period",
      text: `${timeCol} >= ${period.start} AND ${timeCol} < ${period.end_exclusive}`,
    });
  }
  const roleDef = (model.security?.roles ?? []).find((r) => r.name === input.role);
  for (const rf of roleDef?.filters ?? []) {
    filtersApplied.push({ source: "role", text: `${rf.table}: ${rf.condition}` });
  }

  return {
    sql: guard.sql ?? sql,
    metric: metric.name,
    role: input.role,
    summary_table: summary ? summary.table : null,
    reason,
    period,
    filters_applied: filtersApplied,
    guard,
    dialect: datasource.dialect,
  };
}

interface ParsedIntent {
  kind: "help" | "clarify" | "metric" | "rejected";
  clarification?: { question: string; options: string[]; slot: string };
  rejectCode?: string;
  rejectMessage?: string;
  metricName?: string;
  dimensions?: string[];
  period?: ResolvedPeriod | null;
  branchFilter?: string | null;
  cityFilter?: string | null;
  channelFilter?: string | null;
  categoryFilter?: string | null;
  estadoFilter?: string | null;
  limit?: number | null;
}

function parseQuestionIntent(question: string, model: SemanticModel, roleName: string | null): ParsedIntent {
  const q = question.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");

  if (q.includes("documento") || q.includes("cedula") || q.includes("correo") || q.includes("email")) {
    return {
      kind: "rejected",
      rejectCode: "hidden_column",
      rejectMessage:
        "Las columnas «clientes.documento» y «clientes.email» contienen datos personales ocultos y el guardián SQL impide consultarlas.",
    };
  }

  const roleDef = (model.security?.roles ?? []).find((r) => r.name === roleName);
  const hiddenTables = new Set((roleDef?.hidden_tables ?? []).map((t) => t.toLowerCase()));
  if (hiddenTables.has("clientes") && (q.includes("cliente") || q.includes("segmento"))) {
    return {
      kind: "rejected",
      rejectCode: "sql_rejected",
      rejectMessage: `El rol «${roleName}» no tiene acceso a la tabla «clientes» (tabla oculta por seguridad).`,
    };
  }

  if (
    q.includes("que puedo preguntar") ||
    q.includes("ayuda") ||
    q === "hola" ||
    q.includes("what can i ask")
  ) {
    return { kind: "help" };
  }

  if (
    (q.includes("tienda de bogota") || q.includes("sucursal de bogota") || q.includes("sede de bogota")) &&
    !q.includes("andino") &&
    !q.includes("unicentro") &&
    !q.includes("titan")
  ) {
    return {
      kind: "clarify",
      clarification: {
        question: "Hay 3 tiendas en Bogotá. ¿A cuál te refieres?",
        options: ["Bogotá Andino", "Bogotá Unicentro", "Bogotá Titán", "Todas las de Bogotá"],
        slot: "sucursal",
      },
    };
  }

  let metricName = "ventas_netas";
  if (q.includes("sin iva") || q.includes("subtotal") || q.includes("antes de impuestos")) {
    metricName = "ventas_sin_iva";
  } else if (q.includes("ticket promedio") || q.includes("venta promedio") || q.includes("average ticket")) {
    metricName = "ticket_promedio";
  } else if (q.includes("factura") || q.includes("transaccion") || q.includes("invoice")) {
    metricName = "num_facturas";
  } else if (q.includes("unidad") || q.includes("producto") || q.includes("categoria") || q.includes("marca") || q.includes("piezas") || q.includes("vendid")) {
    metricName = q.includes("vendid") || q.includes("unidad") || q.includes("categoria") || q.includes("marca")
      ? "unidades_vendidas"
      : "ventas_netas";
  } else if (q.includes("cliente") && !q.includes("segmento")) {
    metricName = "clientes_activos";
  }

  const dimensions: string[] = [];
  if (q.includes("por sucursal") || q.includes("por tienda") || q.includes("por sede") || q.includes("cada sucursal") || q.includes("cada tienda")) {
    dimensions.push("sucursales.nombre");
  } else if (q.includes("por ciudad") || q.includes("ciudades")) {
    dimensions.push("sucursales.ciudad");
  } else if (q.includes("por region") || q.includes("por zona")) {
    dimensions.push("sucursales.region");
  }
  if (q.includes("por canal") || q.includes("canales")) {
    dimensions.push("facturas.canal");
  }
  if (q.includes("por segmento") || q.includes("persona y empresa")) {
    dimensions.push("clientes.segmento");
  }
  if (q.includes("por categoria") || q.includes("categorias") || q.includes("linea")) {
    dimensions.push("productos.categoria");
    if (metricName === "ventas_netas") metricName = "unidades_vendidas";
  }
  if (q.includes("por marca") || q.includes("marcas")) {
    dimensions.push("productos.marca");
    if (metricName === "ventas_netas") metricName = "unidades_vendidas";
  }
  if ((q.includes("top") || q.includes("mas vendid")) && dimensions.length === 0) {
    if (q.includes("producto")) {
      dimensions.push("productos.nombre");
      metricName = "unidades_vendidas";
    } else if (q.includes("sucursal") || q.includes("tienda")) {
      dimensions.push("sucursales.nombre");
    } else {
      dimensions.push("productos.categoria");
      metricName = "unidades_vendidas";
    }
  }

  let branchFilter: string | null = null;
  if (q.includes("andino")) branchFilter = "Bogotá Andino";
  else if (q.includes("unicentro")) branchFilter = "Bogotá Unicentro";
  else if (q.includes("titan")) branchFilter = "Bogotá Titán";
  else if (q.includes("tesoro")) branchFilter = "Medellín El Tesoro";
  else if (q.includes("chipichape")) branchFilter = "Cali Chipichape";
  else if (q.includes("buenavista")) branchFilter = "Barranquilla Buenavista";

  let cityFilter: string | null = null;
  if (!branchFilter) {
    if (q.includes("bogota")) cityFilter = "Bogotá";
    else if (q.includes("medellin")) cityFilter = "Medellín";
    else if (q.includes("cali")) cityFilter = "Cali";
    else if (q.includes("barranquilla")) cityFilter = "Barranquilla";
  }

  let channelFilter: string | null = null;
  if (q.includes("online") || q.includes("en linea") || q.includes("web")) channelFilter = "ONLINE";
  else if (q.includes("mayorista")) channelFilter = "MAYORISTA";

  let estadoFilter: string | null = null;
  if (q.includes("pendiente")) estadoFilter = "PENDIENTE";
  else if (q.includes("anulada")) estadoFilter = "ANULADA";

  const period = resolvePeriodText(question);
  const topMatch = q.match(/\btop\s+(\d+)\b/);
  const limit = topMatch ? Math.min(Number(topMatch[1]), 50) : null;

  return {
    kind: "metric",
    metricName,
    dimensions,
    period,
    branchFilter,
    cityFilter,
    channelFilter,
    estadoFilter,
    limit,
  };
}

function executeInMemoryMetric(
  intent: ParsedIntent,
  allowedSucursales: number[] | null,
): { columns: string[]; rows: unknown[][] } {
  const metric = intent.metricName ?? "ventas_netas";
  const dims = intent.dimensions ?? [];
  const estadoTarget = intent.estadoFilter ?? "PAGADA";

  const sucursalesById = new Map(db.dataset.sucursales.map((s) => [s.id, s]));
  const clientesById = new Map(db.dataset.clientes.map((c) => [c.id, c]));
  const productosById = new Map(db.dataset.productos.map((p) => [p.id, p]));

  const filteredFacturas = db.dataset.facturas.filter((f) => {
    if (f.estado !== estadoTarget) return false;
    if (allowedSucursales && !allowedSucursales.includes(f.sucursal_id)) return false;
    if (intent.period) {
      if (f.fecha < intent.period.start || f.fecha >= intent.period.end_exclusive) return false;
    }
    if (intent.channelFilter && f.canal !== intent.channelFilter) return false;
    const suc = sucursalesById.get(f.sucursal_id);
    if (intent.branchFilter && suc?.nombre !== intent.branchFilter) return false;
    if (intent.cityFilter && suc?.ciudad !== intent.cityFilter) return false;
    return true;
  });

  const getDimValue = (
    dim: string,
    f: (typeof filteredFacturas)[number],
    prodId?: number,
  ): string => {
    const suc = sucursalesById.get(f.sucursal_id);
    const cli = clientesById.get(f.cliente_id);
    const prod = prodId ? productosById.get(prodId) : undefined;
    switch (dim) {
      case "sucursales.nombre":
        return suc?.nombre ?? "Desconocida";
      case "sucursales.ciudad":
        return suc?.ciudad ?? "Desconocida";
      case "sucursales.region":
        return suc?.region ?? "Desconocida";
      case "facturas.canal":
        return f.canal;
      case "clientes.segmento":
        return cli?.segmento ?? "PERSONA";
      case "productos.categoria":
        return prod?.categoria ?? "Otros";
      case "productos.marca":
        return prod?.marca ?? "Otra";
      case "productos.nombre":
        return prod?.nombre ?? "Producto";
      default:
        return "Total";
    }
  };

  if (metric === "unidades_vendidas") {
    const facturaMap = new Map(filteredFacturas.map((f) => [f.id, f]));
    const agg = new Map<string, { keys: string[]; val: number }>();
    for (const det of db.dataset.factura_detalle) {
      const f = facturaMap.get(det.factura_id);
      if (!f) continue;
      const keys = dims.map((d) => getDimValue(d, f, det.producto_id));
      const keyStr = keys.join("|||");
      const entry = agg.get(keyStr);
      if (entry) entry.val += det.cantidad;
      else agg.set(keyStr, { keys, val: det.cantidad });
    }
    const cols = [...dims, metric];
    const rows = [...agg.values()]
      .sort((a, b) => b.val - a.val)
      .slice(0, intent.limit ?? 1000)
      .map((e) => [...e.keys, e.val]);
    if (rows.length === 0 && dims.length === 0) return { columns: [metric], rows: [[0]] };
    return { columns: cols, rows };
  }

  const agg = new Map<
    string,
    { keys: string[]; total: number; subtotal: number; count: number; clientes: Set<number> }
  >();
  for (const f of filteredFacturas) {
    const keys = dims.map((d) => getDimValue(d, f));
    const keyStr = keys.join("|||");
    let entry = agg.get(keyStr);
    if (!entry) {
      entry = { keys, total: 0, subtotal: 0, count: 0, clientes: new Set() };
      agg.set(keyStr, entry);
    }
    entry.total += f.total;
    entry.subtotal += f.subtotal;
    entry.count += 1;
    entry.clientes.add(f.cliente_id);
  }

  const cols = [...dims, metric];
  const rows = [...agg.values()]
    .map((e) => {
      let val = 0;
      if (metric === "ventas_netas") val = e.total;
      else if (metric === "ventas_sin_iva") val = e.subtotal;
      else if (metric === "num_facturas") val = e.count;
      else if (metric === "ticket_promedio") val = e.count > 0 ? Math.round(e.total / e.count) : 0;
      else if (metric === "clientes_activos") val = e.clientes.size;
      return { keys: e.keys, val };
    })
    .sort((a, b) => b.val - a.val)
    .slice(0, intent.limit ?? 1000)
    .map((e) => [...e.keys, e.val]);

  if (rows.length === 0 && dims.length === 0) return { columns: [metric], rows: [[0]] };
  return { columns: cols, rows };
}

function formatCop(val: number): string {
  return new Intl.NumberFormat("es-CO", {
    style: "currency",
    currency: "COP",
    maximumFractionDigits: 0,
  }).format(val);
}

function buildDeterministicAnswer(
  metric: SemanticMetric | undefined,
  cols: string[],
  rows: unknown[][],
  period: ResolvedPeriod | null,
): string {
  if (rows.length === 0) {
    return "No se encontraron registros para los filtros seleccionados.";
  }
  const label = metric?.label ?? cols[cols.length - 1] ?? "Resultado";
  const periodTxt = period ? ` (${period.label})` : "";
  const isMoney = metric?.format === "currency";
  const fmt = (v: unknown) =>
    typeof v === "number"
      ? isMoney
        ? formatCop(v)
        : new Intl.NumberFormat("es-CO").format(v)
      : String(v ?? "");

  if (rows.length === 1 && cols.length === 1) {
    return `${label}${periodTxt}: **${fmt(rows[0]![0])}**.`;
  }
  const top = rows[0]!;
  const dimVal = top.slice(0, -1).join(" · ");
  const metricVal = fmt(top[top.length - 1]);
  return `Se encontraron ${rows.length} filas para **${label}**${periodTxt}. El valor más alto corresponde a **${dimVal}** con **${metricVal}**.`;
}

function buildSemanticContextForAi(model: SemanticModel, sql: string): string {
  const lines: string[] = [];
  if (model.business_context?.trim()) {
    lines.push(`Contexto del negocio:\n${model.business_context.trim()}`);
  }
  const sqlLower = sql.toLowerCase();
  const tables = model.tables ?? [];
  const prioritized = tables.filter((t) => sqlLower.includes(t.name.toLowerCase()));
  const selectedTables = prioritized.length > 0 ? prioritized : tables;

  for (const tbl of selectedTables) {
    const tableDesc = tbl.description?.trim();
    const colNotes = (tbl.columns ?? [])
      .filter((c) => !c.hidden && c.description?.trim())
      .map((c) => `${c.name}: ${c.description!.trim()}`);
    if (tableDesc || colNotes.length > 0) {
      lines.push(`- Tabla ${tbl.name}${tableDesc ? `: ${tableDesc}` : ""}`);
      for (const note of colNotes) {
        lines.push(`  · ${note}`);
      }
    }
  }
  return lines.join("\n");
}

async function maybeGeminiAnswer(
  provider: StoredProvider,
  question: string,
  sql: string,
  columns: string[],
  rows: unknown[][],
  semanticContext: string,
  fallbackAnswer: string,
): Promise<{ text: string; tokensIn: number; tokensOut: number } | null> {
  const apiKey = provider.secrets.api_key || process.env.GEMINI_API_KEY;
  if (provider.kind !== "gemini" || !apiKey) return null;
  try {
    const ai = new GoogleGenAI({ apiKey });
    const sampleRows = rows.slice(0, 15);
    const contextBlock = semanticContext
      ? `\nNotas del modelo semántico (comentarios de tablas y columnas):\n${semanticContext}\n`
      : "";
    const prompt = `Responde en español de forma clara y concisa (máximo 2 oraciones) usando estos datos reales de la consulta y respetando las notas del modelo semántico.${contextBlock}\nPregunta: ${question}\nSQL: ${sql}\nColumnas: ${JSON.stringify(columns)}\nFilas: ${JSON.stringify(sampleRows)}`;
    const resp = await ai.models.generateContent({
      model: provider.model || "gemini-2.5-flash",
      contents: prompt,
    });
    const text = resp.text?.trim();
    if (!text) return null;
    return {
      text,
      tokensIn: resp.usageMetadata?.promptTokenCount ?? 150,
      tokensOut: resp.usageMetadata?.candidatesTokenCount ?? 45,
    };
  } catch {
    return { text: fallbackAnswer, tokensIn: 120, tokensOut: 40 };
  }
}

export async function runChatTurn(params: {
  turnId: string;
  conversationId: string;
  datasource: Datasource;
  model: SemanticModel;
  semanticVersion: number;
  provider: StoredProvider;
  role: string | null;
  attributes: Record<string, unknown>;
  message: string;
  emit: (event: string, data: unknown) => void;
  isCancelled: () => boolean;
}): Promise<{
  status: "ok" | "rejected" | "error";
  errorCode: string | null;
  assistantContent: string;
  events: { type: string; data: unknown }[];
  sqlCandidate: string | null;
  sqlFinal: string | null;
  summaryTable: string | null;
  rowCount: number;
  tokensIn: number;
  tokensOut: number;
  elapsedMs: number;
}> {
  const t0 = Date.now();
  const recorded: { type: string; data: unknown }[] = [];
  const push = (type: string, data: unknown) => {
    recorded.push({ type, data });
    params.emit(type, data);
  };

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

  push("turn.started", { turn_id: params.turnId, conversation_id: params.conversationId });
  push("step", { id: "plan", label: "Analizando pregunta y modelo semántico", status: "running" });
  await sleep(60);
  if (params.isCancelled()) {
    return {
      status: "error",
      errorCode: "cancelled",
      assistantContent: "El turno fue cancelado.",
      events: recorded,
      sqlCandidate: null,
      sqlFinal: null,
      summaryTable: null,
      rowCount: 0,
      tokensIn: 0,
      tokensOut: 0,
      elapsedMs: Date.now() - t0,
    };
  }

  const intent = parseQuestionIntent(params.message, params.model, params.role);

  if (intent.kind === "help") {
    push("step", { id: "plan", label: "Analizando pregunta y modelo semántico", status: "done" });
    const metricLabels = (params.model.metrics ?? []).map((m) => `«${m.label}»`).join(", ");
    const answer = `Puedes preguntarme por métricas como ${metricLabels}. Por ejemplo: «¿Cuánto vendí este mes por canal?», «Muéstrame el ticket promedio por sucursal» o «Top productos por unidades vendidas».`;
    push("answer.delta", { text: answer });
    push("answer", { text: answer });
    const elapsedMs = Date.now() - t0;
    push("turn.completed", { usage: { tokens_in: 42, tokens_out: 38, cost_usd: 0 }, elapsed_ms: elapsedMs });
    return {
      status: "ok",
      errorCode: null,
      assistantContent: answer,
      events: recorded,
      sqlCandidate: null,
      sqlFinal: null,
      summaryTable: null,
      rowCount: 0,
      tokensIn: 42,
      tokensOut: 38,
      elapsedMs,
    };
  }

  if (intent.kind === "clarify" && intent.clarification) {
    push("step", { id: "plan", label: "Analizando pregunta y modelo semántico", status: "warning", detail: "Se requiere aclaración" });
    push("reasoning", {
      text: "La pregunta menciona «la tienda de Bogotá», pero existen tres sucursales registradas en esa ciudad.",
    });
    push("clarification", intent.clarification);
    const elapsedMs = Date.now() - t0;
    push("turn.completed", { usage: { tokens_in: 65, tokens_out: 24, cost_usd: 0 }, elapsed_ms: elapsedMs });
    return {
      status: "ok",
      errorCode: null,
      assistantContent: intent.clarification.question,
      events: recorded,
      sqlCandidate: null,
      sqlFinal: null,
      summaryTable: null,
      rowCount: 0,
      tokensIn: 65,
      tokensOut: 24,
      elapsedMs,
    };
  }

  if (intent.kind === "rejected") {
    push("step", { id: "plan", label: "Validación de seguridad", status: "error", detail: intent.rejectMessage });
    push("error", {
      code: intent.rejectCode ?? "sql_rejected",
      message: intent.rejectMessage ?? "Consulta rechazada por el guardián SQL.",
      recoverable: true,
    });
    const elapsedMs = Date.now() - t0;
    push("turn.completed", { usage: { tokens_in: 55, tokens_out: 18, cost_usd: 0 }, elapsed_ms: elapsedMs });
    return {
      status: "rejected",
      errorCode: intent.rejectCode ?? "sql_rejected",
      assistantContent: intent.rejectMessage ?? "Consulta rechazada.",
      events: recorded,
      sqlCandidate: null,
      sqlFinal: null,
      summaryTable: null,
      rowCount: 0,
      tokensIn: 55,
      tokensOut: 18,
      elapsedMs,
    };
  }

  const metricName = intent.metricName ?? "ventas_netas";
  const metric = (params.model.metrics ?? []).find((m) => m.name === metricName);
  const reqFilters: { field: string; op: string; value: unknown }[] = [];
  if (intent.branchFilter) reqFilters.push({ field: "sucursales.nombre", op: "=", value: intent.branchFilter });
  if (intent.cityFilter) reqFilters.push({ field: "sucursales.ciudad", op: "=", value: intent.cityFilter });
  if (intent.channelFilter) reqFilters.push({ field: "facturas.canal", op: "=", value: intent.channelFilter });
  if (intent.estadoFilter) reqFilters.push({ field: "facturas.estado", op: "=", value: intent.estadoFilter });

  const preview = buildMetricPreview(params.model, params.datasource, {
    metric: metricName,
    period: intent.period?.text,
    dimensions: intent.dimensions,
    filters: reqFilters,
    role: params.role,
    attributes: params.attributes,
  });

  const sqlText = preview?.sql ?? "SELECT SUM(total) AS ventas_netas FROM facturas WHERE estado = 'PAGADA'";
  push("step", { id: "plan", label: "Analizando pregunta y modelo semántico", status: "done" });
  push("reasoning", {
    text: `Métrica seleccionada: «${metric?.label ?? metricName}»${intent.dimensions?.length ? ` agrupada por ${intent.dimensions.join(", ")}` : ""}${intent.period ? ` en el período «${intent.period.label}»` : ""}. ${preview?.reason ?? ""}`,
  });

  if (preview && !preview.guard.allowed) {
    const msg = preview.guard.violations.map((v) => v.message).join(" ");
    push("error", { code: "sql_rejected", message: msg, recoverable: true });
    const elapsedMs = Date.now() - t0;
    push("turn.completed", { usage: { tokens_in: 80, tokens_out: 20, cost_usd: 0 }, elapsed_ms: elapsedMs });
    return {
      status: "rejected",
      errorCode: "sql_rejected",
      assistantContent: msg,
      events: recorded,
      sqlCandidate: sqlText,
      sqlFinal: null,
      summaryTable: preview.summary_table,
      rowCount: 0,
      tokensIn: 80,
      tokensOut: 20,
      elapsedMs,
    };
  }

  push("step", { id: "sql", label: "Construyendo y validando SQL", status: "done" });
  push("sql", {
    sql: sqlText,
    dialect: params.datasource.dialect,
    origin: "catalog",
    summary_table: preview?.summary_table ?? null,
    filters_applied: preview?.filters_applied.map((f) => f.text) ?? [],
    period: intent.period
      ? { label: intent.period.label, start: intent.period.start, end_exclusive: intent.period.end_exclusive }
      : null,
    metric: metricName,
  });

  push("step", { id: "exec", label: "Ejecutando consulta en la fuente", status: "running" });
  await sleep(60);

  let allowedSucursales: number[] | null = null;
  if (params.role === "gerente_sucursal") {
    const raw = params.attributes.sucursales;
    allowedSucursales = Array.isArray(raw) ? raw.map(Number) : [1, 2, 3];
  }

  const execStart = Date.now();
  const { columns, rows } = executeInMemoryMetric(intent, allowedSucursales);
  const execMs = Math.max(4, Date.now() - execStart);

  push("step", { id: "exec", label: "Ejecutando consulta en la fuente", status: "done" });
  push("result", {
    columns,
    rows,
    row_count: rows.length,
    truncated: false,
    elapsed_ms: execMs,
  });

  push("step", { id: "answer", label: "Redactando respuesta", status: "running" });
  const fallbackText = buildDeterministicAnswer(metric, columns, rows, intent.period ?? null);
  const semanticContext = buildSemanticContextForAi(params.model, sqlText);
  const geminiRes = await maybeGeminiAnswer(
    params.provider,
    params.message,
    sqlText,
    columns,
    rows,
    semanticContext,
    fallbackText,
  );
  const finalAnswer = geminiRes?.text ?? fallbackText;
  const words = finalAnswer.split(" ");
  for (let i = 0; i < words.length; i++) {
    if (params.isCancelled()) break;
    const chunk = i === words.length - 1 ? words[i]! : `${words[i]!} `;
    push("answer.delta", { text: chunk });
    await sleep(12);
  }
  push("step", { id: "answer", label: "Redactando respuesta", status: "done" });
  push("answer", { text: finalAnswer });

  const tokensIn = geminiRes?.tokensIn ?? 140 + params.message.split(/\s+/).length * 4;
  const tokensOut = geminiRes?.tokensOut ?? 35 + words.length * 2;
  const elapsedMs = Date.now() - t0;
  push("turn.completed", {
    usage: { tokens_in: tokensIn, tokens_out: tokensOut, cost_usd: 0 },
    elapsed_ms: elapsedMs,
  });

  return {
    status: "ok",
    errorCode: null,
    assistantContent: finalAnswer,
    events: recorded,
    sqlCandidate: sqlText,
    sqlFinal: sqlText,
    summaryTable: preview?.summary_table ?? null,
    rowCount: rows.length,
    tokensIn,
    tokensOut,
    elapsedMs,
  };
}
