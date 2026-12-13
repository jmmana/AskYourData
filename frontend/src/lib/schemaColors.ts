export interface SchemaTableColorTheme {
  id: string;
  labelEs: string;
  labelEn: string;
  hue: number;
  strokeLight: string;
  strokeDark: string;
  headerBg: string;
  border: string;
  ring: string;
  iconText: string;
  rowTint: string;
}

/**
 * Paleta de alto contraste distribuida en la rueda cromática para que tablas
 * conectadas nunca compartan tonos visualmente parecidos.
 */
export const SCHEMA_TABLE_PALETTE: readonly SchemaTableColorTheme[] = [
  {
    id: "blue",
    labelEs: "Azul",
    labelEn: "Blue",
    hue: 222,
    strokeLight: "#2563EB",
    strokeDark: "#60A5FA",
    headerBg: "bg-blue-50/95 dark:bg-blue-950/60",
    border: "border-blue-300/90 dark:border-blue-700/80",
    ring: "ring-blue-500/35 border-blue-600 dark:border-blue-400 dark:ring-blue-400/30",
    iconText: "text-blue-700 dark:text-blue-300",
    rowTint: "bg-blue-50/50 dark:bg-blue-950/35",
  },
  {
    id: "crimson",
    labelEs: "Rojo",
    labelEn: "Red",
    hue: 0,
    strokeLight: "#DC2626",
    strokeDark: "#F87171",
    headerBg: "bg-red-50/95 dark:bg-red-950/60",
    border: "border-red-300/90 dark:border-red-700/80",
    ring: "ring-red-500/35 border-red-600 dark:border-red-400 dark:ring-red-400/30",
    iconText: "text-red-700 dark:text-red-300",
    rowTint: "bg-red-50/50 dark:bg-red-950/35",
  },
  {
    id: "emerald",
    labelEs: "Verde",
    labelEn: "Green",
    hue: 152,
    strokeLight: "#059669",
    strokeDark: "#34D399",
    headerBg: "bg-emerald-50/95 dark:bg-emerald-950/60",
    border: "border-emerald-300/90 dark:border-emerald-700/80",
    ring: "ring-emerald-500/35 border-emerald-600 dark:border-emerald-400 dark:ring-emerald-400/30",
    iconText: "text-emerald-700 dark:text-emerald-300",
    rowTint: "bg-emerald-50/50 dark:bg-emerald-950/35",
  },
  {
    id: "amber",
    labelEs: "Ámbar",
    labelEn: "Amber",
    hue: 45,
    strokeLight: "#D97706",
    strokeDark: "#FBBF24",
    headerBg: "bg-amber-50/95 dark:bg-amber-950/60",
    border: "border-amber-300/90 dark:border-amber-700/80",
    ring: "ring-amber-500/35 border-amber-600 dark:border-amber-400 dark:ring-amber-400/30",
    iconText: "text-amber-700 dark:text-amber-300",
    rowTint: "bg-amber-50/50 dark:bg-amber-950/35",
  },
  {
    id: "violet",
    labelEs: "Violeta",
    labelEn: "Violet",
    hue: 272,
    strokeLight: "#7C3AED",
    strokeDark: "#A78BFA",
    headerBg: "bg-violet-50/95 dark:bg-violet-950/60",
    border: "border-violet-300/90 dark:border-violet-700/80",
    ring: "ring-violet-500/35 border-violet-600 dark:border-violet-400 dark:ring-violet-400/30",
    iconText: "text-violet-700 dark:text-violet-300",
    rowTint: "bg-violet-50/50 dark:bg-violet-950/35",
  },
  {
    id: "orange",
    labelEs: "Naranja",
    labelEn: "Orange",
    hue: 24,
    strokeLight: "#EA580C",
    strokeDark: "#FB923C",
    headerBg: "bg-orange-50/95 dark:bg-orange-950/60",
    border: "border-orange-300/90 dark:border-orange-700/80",
    ring: "ring-orange-500/35 border-orange-600 dark:border-orange-400 dark:ring-orange-400/30",
    iconText: "text-orange-700 dark:text-orange-300",
    rowTint: "bg-orange-50/50 dark:bg-orange-950/35",
  },
  {
    id: "cyan",
    labelEs: "Cian",
    labelEn: "Cyan",
    hue: 192,
    strokeLight: "#0891B2",
    strokeDark: "#22D3EE",
    headerBg: "bg-cyan-50/95 dark:bg-cyan-950/60",
    border: "border-cyan-300/90 dark:border-cyan-700/80",
    ring: "ring-cyan-500/35 border-cyan-600 dark:border-cyan-400 dark:ring-cyan-400/30",
    iconText: "text-cyan-700 dark:text-cyan-300",
    rowTint: "bg-cyan-50/50 dark:bg-cyan-950/35",
  },
  {
    id: "magenta",
    labelEs: "Magenta",
    labelEn: "Magenta",
    hue: 328,
    strokeLight: "#DB2777",
    strokeDark: "#F472B6",
    headerBg: "bg-pink-50/95 dark:bg-pink-950/60",
    border: "border-pink-300/90 dark:border-pink-700/80",
    ring: "ring-pink-500/35 border-pink-600 dark:border-pink-400 dark:ring-pink-400/30",
    iconText: "text-pink-700 dark:text-pink-300",
    rowTint: "bg-pink-50/50 dark:bg-pink-950/35",
  },
];

export const MIN_CONTRAST_HUE_DIFF = 45;

export interface ColorRuleTableInput {
  name: string;
  color?: string | null;
}

export interface ColorRuleRelationInput {
  from: string;
  to: string;
}

export interface TableColorConflict {
  tableA: string;
  tableB: string;
  hueDiff: number;
  reason: "same" | "similar";
}

function tableNameFromRef(ref: string): string {
  const dot = ref.indexOf(".");
  return (dot === -1 ? ref : ref.slice(0, dot)).trim();
}

export function hueDistance(a: number, b: number): number {
  const diff = Math.abs(a - b) % 360;
  return diff > 180 ? 360 - diff : diff;
}

export function findPaletteTheme(colorId: string | null | undefined): SchemaTableColorTheme | null {
  if (!colorId) return null;
  return SCHEMA_TABLE_PALETTE.find((t) => t.id === colorId) ?? null;
}

/**
 * Regla de coloración por grafo: asigna colores de alto contraste maximizando
 * la separación cromática entre tablas conectadas por relaciones FK.
 */
export function resolveTableThemeMap(
  tables: readonly ColorRuleTableInput[],
  relationships: readonly ColorRuleRelationInput[],
): Map<string, SchemaTableColorTheme> {
  const map = new Map<string, SchemaTableColorTheme>();
  const neighbors = new Map<string, Set<string>>();

  for (const tbl of tables) {
    neighbors.set(tbl.name, new Set());
    const explicit = findPaletteTheme(tbl.color);
    if (explicit) {
      map.set(tbl.name, explicit);
    }
  }

  for (const rel of relationships) {
    const a = tableNameFromRef(rel.from);
    const b = tableNameFromRef(rel.to);
    if (!a || !b || a === b) continue;
    neighbors.get(a)?.add(b);
    neighbors.get(b)?.add(a);
  }

  const unassigned = tables
    .filter((t) => !map.has(t.name))
    .sort((a, b) => (neighbors.get(b.name)?.size ?? 0) - (neighbors.get(a.name)?.size ?? 0));

  for (const tbl of unassigned) {
    const usedCounts = new Map<string, number>();
    for (const theme of map.values()) {
      usedCounts.set(theme.id, (usedCounts.get(theme.id) ?? 0) + 1);
    }

    const adjColors = [...(neighbors.get(tbl.name) ?? [])]
      .map((n) => map.get(n))
      .filter((t): t is SchemaTableColorTheme => Boolean(t));

    const allAssigned = [...map.values()];

    let bestTheme = SCHEMA_TABLE_PALETTE[0]!;
    let bestScore = -Infinity;

    for (const candidate of SCHEMA_TABLE_PALETTE) {
      const sameNeighbor = adjColors.some((n) => n.id === candidate.id);
      const minNeighborHue =
        adjColors.length > 0
          ? Math.min(...adjColors.map((n) => hueDistance(candidate.hue, n.hue)))
          : 180;
      const minGlobalHue =
        allAssigned.length > 0
          ? Math.min(...allAssigned.map((n) => hueDistance(candidate.hue, n.hue)))
          : 180;
      const timesUsed = usedCounts.get(candidate.id) ?? 0;

      // Prioridad: 1) nunca repetir color de vecino, 2) >= 45° de diferencia cromática con vecinos,
      // 3) no repetir color global si hay tonos libres, 4) maximizar distancia cromática.
      const score =
        (sameNeighbor ? -10_000 : 0) +
        (minNeighborHue >= MIN_CONTRAST_HUE_DIFF ? 2_000 : minNeighborHue * 20) +
        (timesUsed === 0 ? 1_000 : -timesUsed * 400) +
        minNeighborHue * 4 +
        minGlobalHue;

      if (score > bestScore) {
        bestScore = score;
        bestTheme = candidate;
      }
    }

    map.set(tbl.name, bestTheme);
  }

  return map;
}

/**
 * Evalúa la regla visual entre tablas conectadas y detecta pares cuyo color
 * es igual o demasiado cercano (< 45° de diferencia cromática).
 */
export function findTableColorConflicts(
  tables: readonly ColorRuleTableInput[],
  relationships: readonly ColorRuleRelationInput[],
  themeMap: Map<string, SchemaTableColorTheme>,
): TableColorConflict[] {
  const seenPairs = new Set<string>();
  const conflicts: TableColorConflict[] = [];
  const validTables = new Set(tables.map((t) => t.name));

  for (const rel of relationships) {
    const a = tableNameFromRef(rel.from);
    const b = tableNameFromRef(rel.to);
    if (!a || !b || a === b || !validTables.has(a) || !validTables.has(b)) continue;

    const key = a < b ? `${a}::${b}` : `${b}::${a}`;
    if (seenPairs.has(key)) continue;
    seenPairs.add(key);

    const themeA = themeMap.get(a);
    const themeB = themeMap.get(b);
    if (!themeA || !themeB) continue;

    const diff = hueDistance(themeA.hue, themeB.hue);
    if (themeA.id === themeB.id) {
      conflicts.push({ tableA: a, tableB: b, hueDiff: diff, reason: "same" });
    } else if (diff < MIN_CONTRAST_HUE_DIFF) {
      conflicts.push({ tableA: a, tableB: b, hueDiff: diff, reason: "similar" });
    }
  }

  return conflicts;
}
