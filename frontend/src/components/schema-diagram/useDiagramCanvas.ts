import {
  useEdgesState,
  useNodesState,
  useReactFlow,
} from "@xyflow/react";
import { useCallback, useEffect, type RefObject } from "react";
import {
  readStoredLayout,
  writeStoredLayout,
  type LayoutMode,
} from "@/lib/diagramLayout";
import type { SchemaTableColorTheme } from "@/lib/schemaColors";
import type {
  DiagramSelection,
  PointMap,
  SchemaFlowEdge,
  SchemaFlowNode,
  SchemaFlowProps,
} from "./types";
import { refreshSchemaNodes } from "./buildNodes";
import { useGraphBuilders } from "./useGraphBuilders";
import { useNodeDragging } from "./useNodeDragging";
import type { EdgeRouting } from "./useEdgeRouting";

interface DiagramCanvasOptions extends Pick<SchemaFlowProps, "tables" | "relationships"> {
  effectiveTables: SchemaFlowProps["tables"];
  tableAccentMap: Map<string, SchemaTableColorTheme>;
  resolvedStorageKey: string;
  layoutMode: LayoutMode;
  setLayoutMode: (mode: LayoutMode) => void;
  search: string;
  setSearch: (value: string) => void;
  selection: DiagramSelection;
  setSelectedTable: (table: string | null) => void;
  setSelectedColumn: (column: string | null) => void;
  setSelectedEdgeId: (edgeId: string | null) => void;
  animatedEdges: boolean;
  isDark: boolean;
  positionsRef: RefObject<PointMap>;
  routing: EdgeRouting;
  onSelectEdge: (edgeId: string) => void;
  onSelectColumn: (tableName: string, columnName: string) => void;
}

/** Nodos y conexiones en pantalla: se arman, se arrastran, se guardan y se reordenan. */
export function useDiagramCanvas({
  tables,
  relationships,
  effectiveTables,
  tableAccentMap,
  resolvedStorageKey,
  layoutMode,
  setLayoutMode,
  search,
  setSearch,
  selection: { table: selectedTable, column: selectedColumn, edgeId: selectedEdgeId },
  setSelectedTable,
  setSelectedColumn,
  setSelectedEdgeId,
  animatedEdges,
  isDark,
  positionsRef,
  routing,
  onSelectEdge,
  onSelectColumn,
}: DiagramCanvasOptions) {
  const { fitView } = useReactFlow<SchemaFlowNode, SchemaFlowEdge>();
  const {
    edgeSideOverrides,
    edgeWaypoints,
    edgeSideOverridesRef,
    edgeWaypointsRef,
    clearRouting,
  } = routing;

  const { buildNodes, buildEdges } = useGraphBuilders({
    effectiveTables,
    relationships,
    tableAccentMap,
    routing,
    onSelectEdge,
    onSelectColumn,
  });

  const [nodes, setNodes, onNodesChange] = useNodesState<SchemaFlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<SchemaFlowEdge>([]);

  const syncPositionsRef = useCallback((nextNodes: SchemaFlowNode[]) => {
    const nextPositions: Record<string, { x: number; y: number }> = {};
    for (const n of nextNodes) {
      nextPositions[n.id] = { x: Math.round(n.position.x), y: Math.round(n.position.y) };
    }
    positionsRef.current = nextPositions;
    return nextPositions;
  }, [positionsRef]);

  // Reconstruir nodos al abrir o cambiar esquema/fuente restaurando posiciones, lados y rutas guardadas
  useEffect(() => {
    const stored = readStoredLayout(resolvedStorageKey);
    const activeMode = stored?.layoutMode ?? layoutMode;
    const activeSides = stored?.edgeSides ?? edgeSideOverridesRef.current;
    edgeSideOverridesRef.current = activeSides;
    const activeWaypoints = stored?.edgeWaypoints ?? edgeWaypointsRef.current;
    edgeWaypointsRef.current = activeWaypoints;
    const nextNodes = buildNodes(
      activeMode,
      search,
      selectedTable,
      selectedColumn,
      isDark,
      stored?.positions,
    );
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(
      buildEdges(
        selectedTable,
        selectedEdgeId,
        animatedEdges,
        isDark,
        nextPositions,
        activeSides,
        activeWaypoints,
      ),
    );
    const timer = window.setTimeout(() => {
      void fitView({ padding: "6%", duration: 220 });
    }, 30);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tables, relationships, resolvedStorageKey]);

  // Actualizar resaltado / tema / colores / comentarios sin perder posiciones arrastradas
  useEffect(() => {
    setNodes((prev) =>
      refreshSchemaNodes(prev, {
        tables: effectiveTables,
        relationships,
        tableAccentMap,
        search,
        selectedTable,
        selectedColumn,
        isDark,
      }),
    );
  }, [
    search,
    selectedTable,
    selectedColumn,
    effectiveTables,
    relationships,
    isDark,
    tableAccentMap,
    setNodes,
  ]);

  useEffect(() => {
    setEdges(
      buildEdges(
        selectedTable,
        selectedEdgeId,
        animatedEdges,
        isDark,
        positionsRef.current,
        edgeSideOverrides,
        edgeWaypoints,
      ),
    );
  }, [
    selectedTable,
    selectedEdgeId,
    animatedEdges,
    isDark,
    edgeSideOverrides,
    edgeWaypoints,
    buildEdges,
    setEdges,
    positionsRef,
  ]);

  const refreshAutoEdgeHandles = useCallback(() => {
    const nextEdges = buildEdges(
      selectedTable,
      selectedEdgeId,
      animatedEdges,
      isDark,
      positionsRef.current,
      edgeSideOverrides,
      edgeWaypointsRef.current,
    );
    setEdges(nextEdges);
  }, [
    buildEdges,
    selectedTable,
    selectedEdgeId,
    animatedEdges,
    isDark,
    edgeSideOverrides,
    setEdges,
    edgeWaypointsRef,
    positionsRef,
  ]);

  const { handleNodesChange, handleNodeDragStop } = useNodeDragging({
    onNodesChange,
    refreshAutoEdgeHandles,
    resolvedStorageKey,
    layoutMode,
    positionsRef,
    routing,
  });

  const handleSelectLayout = (nextMode: LayoutMode) => {
    setLayoutMode(nextMode);
    clearRouting();
    setSelectedEdgeId(null);
    writeStoredLayout(resolvedStorageKey, {
      layoutMode: nextMode,
      positions: {},
      edgeSides: {},
      edgeWaypoints: {},
    });
    const nextNodes = buildNodes(nextMode, search, selectedTable, selectedColumn, isDark);
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(buildEdges(selectedTable, null, animatedEdges, isDark, nextPositions, {}, {}));
    window.setTimeout(() => {
      void fitView({ padding: "6%", duration: 220 });
    }, 20);
  };

  const handleResetLayout = () => {
    setSelectedTable(null);
    setSelectedColumn(null);
    setSelectedEdgeId(null);
    clearRouting();
    setSearch("");
    writeStoredLayout(resolvedStorageKey, {
      layoutMode,
      positions: {},
      edgeSides: {},
      edgeWaypoints: {},
    });
    const nextNodes = buildNodes(layoutMode, "", null, null, isDark);
    const nextPositions = syncPositionsRef(nextNodes);
    setNodes(nextNodes);
    setEdges(buildEdges(null, null, animatedEdges, isDark, nextPositions, {}, {}));
    window.setTimeout(() => {
      void fitView({ padding: "6%", duration: 250 });
    }, 20);
  };

  return {
    nodes,
    edges,
    onEdgesChange,
    handleNodesChange,
    handleNodeDragStop,
    handleSelectLayout,
    handleResetLayout,
  };
}
