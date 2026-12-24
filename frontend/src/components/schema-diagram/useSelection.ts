import { useCallback, useState } from "react";

/** Lo que la persona tiene elegido: una tabla (y quizá una columna suya) o una línea. */
export function useSelection() {
  const [selectedTable, setSelectedTable] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const closeTable = () => {
    setSelectedTable(null);
    setSelectedColumn(null);
  };
  return {
    selectedTable,
    selectedColumn,
    selectedEdgeId,
    selectEdge: setSelectedEdgeId,
    setColumn: setSelectedColumn,
    closeTable,
    clearSelection: () => {
      closeTable();
      setSelectedEdgeId(null);
    },
    toggleTable: (tableName: string) => {
      setSelectedEdgeId(null);
      setSelectedColumn(null);
      setSelectedTable((prev) => (prev === tableName ? null : tableName));
    },
    selectColumn: (tableName: string, columnName: string) => {
      setSelectedEdgeId(null);
      setSelectedTable(tableName);
      setSelectedColumn(columnName);
    },
    toggleEdge: useCallback(
      (edgeId: string) => setSelectedEdgeId((prev) => (prev === edgeId ? null : edgeId)),
      [],
    ),
  };
}
