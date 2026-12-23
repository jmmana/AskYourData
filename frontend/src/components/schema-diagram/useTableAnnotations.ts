import { useMemo, useState } from "react";
import { findTableColorConflicts, resolveTableThemeMap } from "@/lib/schemaColors";
import type { SchemaFlowProps } from "./types";

type AnnotationProps = Pick<
  SchemaFlowProps,
  "tables" | "relationships" | "onTableColorChange" | "onSaveTableAnnotations"
>;

/** Colores y comentarios de las tablas: lo recién editado manda sobre lo que trae el modelo. */
export function useTableAnnotations({
  tables,
  relationships,
  onTableColorChange,
  onSaveTableAnnotations,
}: AnnotationProps) {
  const [localColorOverrides, setLocalColorOverrides] = useState<Record<string, string | null>>({});
  const [localTableDescriptions, setLocalTableDescriptions] = useState<Record<string, string | null>>({});
  const [localColumnComments, setLocalColumnComments] = useState<
    Record<string, Record<string, string | null>>
  >({});

  const effectiveTables = useMemo(
    () =>
      tables.map((tbl) => {
        const hasDescOverride = Object.prototype.hasOwnProperty.call(
          localTableDescriptions,
          tbl.name,
        );
        const colOverrides = localColumnComments[tbl.name];
        return {
          ...tbl,
          color: Object.prototype.hasOwnProperty.call(localColorOverrides, tbl.name)
            ? localColorOverrides[tbl.name]
            : tbl.color,
          description: hasDescOverride ? localTableDescriptions[tbl.name] : tbl.description,
          columns: (tbl.columns ?? []).map((c) =>
            colOverrides && Object.prototype.hasOwnProperty.call(colOverrides, c.name)
              ? { ...c, description: colOverrides[c.name] }
              : c,
          ),
        };
      }),
    [tables, localColorOverrides, localTableDescriptions, localColumnComments],
  );

  const tableAccentMap = useMemo(
    () => resolveTableThemeMap(effectiveTables, relationships),
    [effectiveTables, relationships],
  );

  const colorConflicts = useMemo(
    () => findTableColorConflicts(effectiveTables, relationships, tableAccentMap),
    [effectiveTables, relationships, tableAccentMap],
  );

  const saveTableColor = async (tableName: string, color: string | null) => {
    try {
      await onSaveTableAnnotations?.({ tableName, color });
    } catch {
      // No se guardó: el diagrama vuelve a mostrar el color que tiene el modelo.
      setLocalColorOverrides((prev) => {
        const next = { ...prev };
        delete next[tableName];
        return next;
      });
    }
  };

  const applyContrastRule = () => {
    const nextOverrides: Record<string, string | null> = {};
    const pending: string[] = [];
    for (const tbl of tables) {
      nextOverrides[tbl.name] = null;
      if (onTableColorChange) {
        onTableColorChange(tbl.name, null);
      } else if (localColorOverrides[tbl.name] ?? tbl.color) {
        pending.push(tbl.name);
      }
    }
    setLocalColorOverrides(nextOverrides);
    // De una en una: cada cambio publica una versión del modelo y en paralelo chocarían.
    void (async () => {
      for (const tableName of pending) await saveTableColor(tableName, null);
    })();
  };

  const handlePickTableColor = (tableName: string, colorId: string | null) => {
    setLocalColorOverrides((prev) => ({ ...prev, [tableName]: colorId }));
    if (onTableColorChange) {
      onTableColorChange(tableName, colorId);
    } else {
      void saveTableColor(tableName, colorId);
    }
  };

  const handleSaveAnnotationsForTable = async (
    tableName: string,
    payload: { description: string | null; columnComments: Record<string, string | null> },
  ): Promise<boolean> => {
    setLocalTableDescriptions((prev) => ({ ...prev, [tableName]: payload.description }));
    setLocalColumnComments((prev) => ({ ...prev, [tableName]: payload.columnComments }));
    if (!onSaveTableAnnotations) return true;
    try {
      const colorOverride = Object.prototype.hasOwnProperty.call(localColorOverrides, tableName)
        ? localColorOverrides[tableName]
        : undefined;
      await onSaveTableAnnotations({
        tableName,
        description: payload.description,
        color: colorOverride,
        columnComments: payload.columnComments,
      });
      return true;
    } catch {
      return false;
    }
  };

  return {
    effectiveTables,
    tableAccentMap,
    colorConflicts,
    applyContrastRule,
    handlePickTableColor,
    handleSaveAnnotationsForTable,
  };
}
