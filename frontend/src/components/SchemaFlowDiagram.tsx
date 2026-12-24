import { useEffect, useMemo, useRef, useState } from "react";
import type { WarDiagramHandle } from "@warlockcode/warui-react";
import { WarCardDiagram } from "@/components/WarCardDiagram";
import { exportDiagramAsPng } from "@/lib/diagramExport";
import { makeRelationKey, resolveDiagramStorageKey, type LayoutMode } from "@/lib/diagramLayout";
import { useI18n } from "@/lib/i18n";
import { useTheme } from "@/lib/theme";
import type { EdgeEnd, SchemaFlowProps } from "./schema-diagram/types";
import { cardSize } from "./schema-diagram/buildCards";
import { edgeIdOf } from "./schema-diagram/buildEdges";
import { TableCard } from "./schema-diagram/TableCard";
import { EdgeEndHandle, EdgeLabel } from "./schema-diagram/EdgeLabel";
import { toExportItems } from "./schema-diagram/exportItems";
import { TableSideInspector } from "./schema-diagram/TableSideInspector";
import { useTableAnnotations } from "./schema-diagram/useTableAnnotations";
import { useDiagramLayout } from "./schema-diagram/useDiagramLayout";
import { useEdgeEnds } from "./schema-diagram/useEdgeEnds";
import { useSchemaGraph } from "./schema-diagram/useSchemaGraph";
import { useSelection } from "./schema-diagram/useSelection";
import { useSelectionDetails } from "./schema-diagram/useSelectionDetails";
import { SearchPanel } from "./schema-diagram/SearchPanel";
import { ToolsPanel } from "./schema-diagram/ToolsPanel";
import { MinimapButton } from "./schema-diagram/MinimapButton";
import { EdgePanel } from "./schema-diagram/EdgePanel";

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
  const { t, locale } = useI18n();
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const diagramRef = useRef<WarDiagramHandle>(null);

  const [exportSaved, setExportSaved] = useState(false);
  const [minimapOpen, setMinimapOpen] = useState(false);
  const [animatedEdges, setAnimatedEdges] = useState(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return true;
    return !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });
  const [search, setSearch] = useState("");
  const [expanded, setExpanded] = useState<ReadonlySet<string>>(new Set());
  const {
    selectedTable,
    selectedColumn,
    selectedEdgeId,
    selectEdge,
    setColumn,
    closeTable,
    clearSelection,
    toggleTable,
    selectColumn,
    toggleEdge,
  } = useSelection();

  const {
    effectiveTables,
    tableAccentMap,
    colorConflicts,
    applyContrastRule,
    handlePickTableColor,
    handleSaveAnnotationsForTable,
  } = useTableAnnotations({ tables, relationships, onTableColorChange, onSaveTableAnnotations });

  const { layout, change, moveEnd, chooseSide, setRoute, resetRoute, reset } =
    useDiagramLayout(resolvedStorageKey);
  const layoutMode = layout.layoutMode ?? "flow";
  const { positions, cards, nodes, edges, labels } = useSchemaGraph({
    tables: effectiveTables,
    relationships,
    tableAccentMap,
    layout,
    expanded,
    search,
    selectedTable,
    selectedColumn,
    selectedEdgeId,
    animate: animatedEdges,
    isDark,
  });
  const selectedNodes = useMemo(() => (selectedTable ? [selectedTable] : []), [selectedTable]);
  const selectedEdges = useMemo(() => (selectedEdgeId ? [selectedEdgeId] : []), [selectedEdgeId]);

  // Encuadra cuando las tablas ya están en su sitio nuevo.
  const [fits, setFits] = useState(0);
  useEffect(() => {
    if (fits > 0) diagramRef.current?.fitView();
  }, [fits]);
  const arrange = (mode: LayoutMode) => {
    selectEdge(null);
    reset(mode);
    setFits((count) => count + 1);
  };

  const handleExportPng = async () => {
    const host = diagramRef.current?.getInstance();
    if (!host) return;
    const ok = await exportDiagramAsPng({
      ...toExportItems(host, nodes, edges, cards, labels),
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
    layout,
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

  const selectedEdge = edges.find((edge) => edge.id === selectedEdgeId);
  const { ends, startDrag } = useEdgeEnds({
    diagramRef,
    nodes,
    edge: selectedEdge,
    onMove: (end, to, commit) => {
      if (selectedRelation) moveEnd(selectedRelation, end, to, commit);
    },
  });
  const renderEnd = (end: EdgeEnd, tableName: string) => {
    const card = cards.get(tableName);
    if (!card || !ends || !selectedEdgeMeta || selectedEdge?.[end].nodeId !== tableName) return null;
    return (
      <EdgeEndHandle
        key={end}
        at={ends[end]}
        size={cardSize(card)}
        color={card.accentColor}
        label={t(end === "source" ? "chat.diagramEdgeDragSource" : "chat.diagramEdgeDragTarget", {
          relation: `${selectedEdgeMeta.fromText} → ${selectedEdgeMeta.toText}`,
        })}
        onPointerDown={(event) => startDrag(event, end)}
      />
    );
  };

  return (
    <div data-theme={resolvedTheme} className="relative flex h-full w-full overflow-hidden bg-background">
      <div className="@container relative min-w-0 flex-1">
        <WarCardDiagram
          diagramRef={diagramRef}
          label={t("chat.diagramTitle")}
          nodes={nodes}
          edges={edges}
          minZoom={0.25}
          maxZoom={1.8}
          minimap={minimapOpen}
          editing={{
            selectedNodes,
            selectedEdges,
            onNodeClick: toggleTable,
            onEdgeClick: toggleEdge,
            onClear: clearSelection,
            onRouteChange: (id, points) => {
              const rel = relationships.find((item, index) => edgeIdOf(item, index) === id);
              if (rel) setRoute(makeRelationKey(rel), points);
              selectEdge(id);
            },
          }}
          onNodeMove={(id, position) => change({ positions: { ...positions, [id]: position } })}
          renderNode={({ id }) => {
            const card = cards.get(id);
            return (
              card && (
                <TableCard
                  card={card}
                  onSelectColumn={selectColumn}
                  onToggle={(tableName) =>
                    setExpanded((prev) => {
                      const next = new Set(prev);
                      if (!next.delete(tableName)) next.add(tableName);
                      return next;
                    })
                  }
                >
                  {renderEnd("source", id)}
                  {renderEnd("target", id)}
                </TableCard>
              )
            );
          }}
          renderEdgeLabel={({ id }) => {
            const label = labels.get(id);
            return label?.text ? <EdgeLabel label={label} onSelect={() => toggleEdge(id)} /> : null;
          }}
          panels={{
            topLeft: (
              <SearchPanel
                tables={effectiveTables}
                tableAccentMap={tableAccentMap}
                colorConflicts={colorConflicts}
                isDark={isDark}
                search={search}
                selectedTable={selectedTable}
                onSearch={setSearch}
                onToggleTable={toggleTable}
                onFixColors={applyContrastRule}
              />
            ),
            topRight: (
              <ToolsPanel
                layoutMode={layoutMode}
                animatedEdges={animatedEdges}
                exportSaved={exportSaved}
                onSelectLayout={arrange}
                onToggleAnimated={() => setAnimatedEdges((prev) => !prev)}
                onReset={() => {
                  clearSelection();
                  setSearch("");
                  arrange(layoutMode);
                }}
                onFit={() => diagramRef.current?.fitView()}
                onExport={() => void handleExportPng()}
              />
            ),
            bottomRight: (
<MinimapButton open={minimapOpen} onToggle={() => setMinimapOpen((prev) => !prev)} />
            ),
          }}
        />
        <EdgePanel
          edge={selectedEdgeMeta}
          onUpdateSide={chooseSide}
          onResetPath={resetRoute}
          onClose={() => selectEdge(null)}
        />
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
          onClose={closeTable}
          onSelectColumn={setColumn}
          onPickColor={(colorId) => handlePickTableColor(selectedTableMeta.name, colorId)}
          onSelectRelation={toggleEdge}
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
    <SchemaFlowInner key={resolvedStorageKey} {...props} resolvedStorageKey={resolvedStorageKey} />
  );
}
