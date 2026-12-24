import type { OnNodeDrag, OnNodesChange } from "@xyflow/react";
import { useCallback, type RefObject } from "react";
import { writeStoredLayout, type LayoutMode } from "@/lib/diagramLayout";
import type { PointMap, SchemaFlowNode } from "./types";
import type { EdgeRouting } from "./useEdgeRouting";

interface NodeDraggingOptions {
  onNodesChange: OnNodesChange<SchemaFlowNode>;
  refreshAutoEdgeHandles: () => void;
  resolvedStorageKey: string;
  layoutMode: LayoutMode;
  positionsRef: RefObject<PointMap>;
  routing: Pick<EdgeRouting, "edgeSideOverrides" | "edgeWaypointsRef">;
}

/** Arrastre de tablas: las conexiones siguen a la tabla y la posición queda guardada al soltar. */
export function useNodeDragging({
  onNodesChange,
  refreshAutoEdgeHandles,
  resolvedStorageKey,
  layoutMode,
  positionsRef,
  routing: { edgeSideOverrides, edgeWaypointsRef },
}: NodeDraggingOptions) {
  const handleNodesChange: OnNodesChange<SchemaFlowNode> = useCallback(
    (changes) => {
      onNodesChange(changes);
      let hasPositionChange = false;
      let shouldPersist = false;
      for (const change of changes.getByType("position")) {
        hasPositionChange = true;
        if (change.position) {
          positionsRef.current[change.id] = {
            x: Math.round(change.position.x),
            y: Math.round(change.position.y),
          };
        }
        if (change.dragging === false) {
          shouldPersist = true;
        }
      }
      if (hasPositionChange) {
        refreshAutoEdgeHandles();
      }
      if (shouldPersist) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: edgeSideOverrides,
          edgeWaypoints: { ...edgeWaypointsRef.current },
        });
      }
    },
    [onNodesChange, refreshAutoEdgeHandles, resolvedStorageKey, layoutMode, edgeSideOverrides, edgeWaypointsRef, positionsRef],
  );

  const handleNodeDragStop: OnNodeDrag<SchemaFlowNode> = useCallback(
    (_event, draggedNode, draggedNodes) => {
      const updated = draggedNodes.length > 0 ? draggedNodes : [draggedNode];
      for (const n of updated) {
        positionsRef.current[n.id] = {
          x: Math.round(n.position.x),
          y: Math.round(n.position.y),
        };
      }
      refreshAutoEdgeHandles();
      writeStoredLayout(resolvedStorageKey, {
        layoutMode,
        positions: { ...positionsRef.current },
        edgeSides: edgeSideOverrides,
        edgeWaypoints: { ...edgeWaypointsRef.current },
      });
    },
    [refreshAutoEdgeHandles, resolvedStorageKey, layoutMode, edgeSideOverrides, edgeWaypointsRef, positionsRef],
  );

  return { handleNodesChange, handleNodeDragStop };
}
