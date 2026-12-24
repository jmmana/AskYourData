import "@xyflow/react/dist/style.css";
import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
} from "@xyflow/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { exportDiagramAsPng } from "@/lib/diagramExport";
import { readStoredLayout, resolveDiagramStorageKey, type LayoutMode } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import type {
  PointMap,
  SchemaFlowEdge,
  SchemaFlowNode,
  SchemaFlowProps,
} from "./schema-diagram/types";
import { SchemaTableNode } from "./schema-diagram/TableNode";
import { SchemaDataFlowEdge } from "./schema-diagram/DataFlowEdge";
import { toExportItems } from "./schema-diagram/exportItems";
import { TableSideInspector } from "./schema-diagram/TableSideInspector";
import { useTableAnnotations } from "./schema-diagram/useTableAnnotations";
import { useEdgeRouting } from "./schema-diagram/useEdgeRouting";
import { useDiagramCanvas } from "./schema-diagram/useDiagramCanvas";
import { useSelectionDetails } from "./schema-diagram/useSelectionDetails";
import { SearchPanel } from "./schema-diagram/SearchPanel";
import { ToolsPanel } from "./schema-diagram/ToolsPanel";
import { DiagramMinimap } from "./schema-diagram/DiagramMinimap";
import { EdgePanel } from "./schema-diagram/EdgePanel";

const nodeTypes = { schemaTable: SchemaTableNode };
const edgeTypes = { schemaFlow: SchemaDataFlowEdge };

interface SchemaFlowInnerProps extends SchemaFlowProps {
  resolvedStorageKey: string;
}

function SchemaFlowInner({
  tables,
  relationships,
  resolvedStorageKey,
  onAskTable,
  onTableColorChange,
  onSaveTableAnnotations,
  onSelect,
}: SchemaFlowInnerProps) {
  const { locale } = useI18n();
  const { resolvedTheme } = useTheme();
  const { fitView, getNodes } = useReactFlow<SchemaFlowNode, SchemaFlowEdge>();

  const [layoutMode, setLayoutMode] = useState<LayoutMode>(
    () => readStoredLayout(resolvedStorageKey)?.layoutMode ?? "flow",
  );
  const [exportSaved, setExportSaved] = useState(false);
  const [animatedEdges, setAnimatedEdges] = useState(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return true;
    return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  const [search, setSearch] = useState("");
  const [selectedTable, setSelectedTable] = useState<string | null>(null);
  const [selectedColumn, setSelectedColumn] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const positionsRef = useRef<PointMap>({});

  const isDark = resolvedTheme === "dark";

  const {
    effectiveTables,
    tableAccentMap,
    colorConflicts,
    applyContrastRule,
    handlePickTableColor,
    handleSaveAnnotationsForTable,
  } = useTableAnnotations({ tables, relationships, onTableColorChange, onSaveTableAnnotations });

  const routing = useEdgeRouting({
    resolvedStorageKey,
    layoutMode,
    positionsRef,
    setSelectedEdgeId,
  });

  const handleSelectEdge = useCallback((edgeId: string) => {
    setSelectedEdgeId((prev) => (prev === edgeId ? null : edgeId));
  }, []);

  const handleSelectColumn = useCallback((tableName: string, columnName: string) => {
    setSelectedEdgeId(null);
    setSelectedTable(tableName);
    setSelectedColumn(columnName);
  }, []);

  const {
    nodes,
    edges,
    onEdgesChange,
    handleNodesChange,
    handleNodeDragStop,
    handleSelectLayout,
    handleResetLayout,
  } = useDiagramCanvas({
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
    onSelectEdge: handleSelectEdge,
    onSelectColumn: handleSelectColumn,
  });

  const handleExportPng = async () => {
    const ok = await exportDiagramAsPng({
      ...toExportItems(getNodes(), edges, tableAccentMap, isDark),
      isDark,
      filename: "esquema-er.png",
    });
    if (ok) {
      setExportSaved(true);
      window.setTimeout(() => setExportSaved(false), 2500);
    }
  };

  const {
    selectedTableMeta,
    selectedAccent,
    selectedRelations,
    selectedEdgeMeta,
    selectedTableHasConflict,
  } = useSelectionDetails({
    selectedTable,
    selectedEdgeId,
    effectiveTables,
    relationships,
    tableAccentMap,
    colorConflicts,
    routing,
    isDark,
  });

  const selectedRelation = selectedEdgeMeta?.relKey;
  useEffect(() => {
    if (selectedRelation) {
      onSelect?.({ target_kind: "relationship", target_ref: selectedRelation });
    } else if (selectedTable && selectedColumn) {
      onSelect?.({ target_kind: "column", target_ref: `${selectedTable}.${selectedColumn}` });
    } else {
      onSelect?.(selectedTable ? { target_kind: "table", target_ref: selectedTable } : null);
    }
  }, [onSelect, selectedRelation, selectedTable, selectedColumn]);

  return (
    <div data-theme={resolvedTheme} className="relative flex h-full w-full overflow-hidden bg-background">
      <div className="relative min-w-0 flex-1">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodesChange={handleNodesChange}
          onNodeDragStop={handleNodeDragStop}
          onEdgesChange={onEdgesChange}
          onNodeClick={(_event, node) => {
            setSelectedEdgeId(null);
            setSelectedColumn(null);
            setSelectedTable((prev) => (prev === node.id ? null : node.id));
          }}
          onEdgeClick={(_event, edge) => handleSelectEdge(edge.id)}
          onPaneClick={() => {
            setSelectedTable(null);
            setSelectedColumn(null);
            setSelectedEdgeId(null);
          }}
          fitView
          fitViewOptions={{ padding: "6%" }}
          minZoom={0.25}
          maxZoom={1.8}
          proOptions={{ hideAttribution: true }}
        >
          <Background
            variant={BackgroundVariant.Dots}
            gap={20}
            size={1.25}
            color={isDark ? "#334155" : "#CBD5E1"}
          />

          <Controls position="bottom-left" showInteractive className="!shadow-sm" />

          <DiagramMinimap tableAccentMap={tableAccentMap} isDark={isDark} />

          <SearchPanel
            tables={effectiveTables}
            tableAccentMap={tableAccentMap}
            colorConflicts={colorConflicts}
            isDark={isDark}
            search={search}
            selectedTable={selectedTable}
            onSearch={setSearch}
            onToggleTable={(tableName) => {
              setSelectedColumn(null);
              setSelectedTable((prev) => (prev === tableName ? null : tableName));
            }}
            onFixColors={applyContrastRule}
          />

          <ToolsPanel
            layoutMode={layoutMode}
            animatedEdges={animatedEdges}
            exportSaved={exportSaved}
            onSelectLayout={handleSelectLayout}
            onToggleAnimated={() => setAnimatedEdges((prev) => !prev)}
            onReset={handleResetLayout}
            onFit={() => void fitView({ padding: "6%", duration: 250 })}
            onExport={() => void handleExportPng()}
          />

          <EdgePanel
            edge={selectedEdgeMeta}
            onUpdateSide={routing.handleUpdateEdgeSide}
            onResetPath={routing.handleResetEdgeWaypoint}
            onClose={() => setSelectedEdgeId(null)}
          />
        </ReactFlow>
      </div>

      {selectedTableMeta && selectedAccent && (
        <TableSideInspector
          key={selectedTableMeta.name}
          table={selectedTableMeta}
          accent={selectedAccent}
          isDark={isDark}
          locale={locale}
          hasColorConflict={selectedTableHasConflict}
          activeColumn={selectedColumn}
          relations={selectedRelations}
          onClose={() => {
            setSelectedTable(null);
            setSelectedColumn(null);
          }}
          onSelectColumn={(colName) => setSelectedColumn(colName)}
          onPickColor={(colorId) => handlePickTableColor(selectedTableMeta.name, colorId)}
          onSelectRelation={(edgeId) => handleSelectEdge(edgeId)}
          onSaveAnnotations={(payload) =>
            handleSaveAnnotationsForTable(selectedTableMeta.name, payload)
          }
          onAskTable={onAskTable}
        />
      )}
    </div>
  );
}

export function SchemaFlowDiagram(props: SchemaFlowProps) {
  const resolvedStorageKey = useMemo(
    () => resolveDiagramStorageKey(props.storageKey, props.tables),
    [props.storageKey, props.tables],
  );

  return (
    <ReactFlowProvider>
      <SchemaFlowInner
        key={resolvedStorageKey}
        {...props}
        resolvedStorageKey={resolvedStorageKey}
      />
    </ReactFlowProvider>
  );
}
