import { useReactFlow } from "@xyflow/react";
import { useCallback, useEffect, useRef } from "react";
import {
  DIAGRAM_NODE_WIDTH,
  projectPointToNodePerimeter,
  type DiagramNodeRect,
} from "@/lib/diagramExport";
import type { SchemaEdgeData } from "./types";

interface EdgeDragTarget {
  id: string;
  source: string;
  target: string;
  relKey: string;
  data: SchemaEdgeData | undefined;
}

/** Arrastre de una conexión: su línea completa o uno de sus dos extremos. */
export function useEdgeDrag({ id, source, target, relKey, data }: EdgeDragTarget) {
  const { screenToFlowPosition, getNode } = useReactFlow();
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const suppressClickRef = useRef(false);

  useEffect(() => {
    return () => {
      dragCleanupRef.current?.();
    };
  }, []);

  const startEdgeDrag = useCallback(
    (event: React.PointerEvent<Element>) => {
      if (event.button !== 0 || !data?.onMoveEdge) return;
      event.stopPropagation();
      event.preventDefault();
      dragCleanupRef.current?.();

      const startX = event.clientX;
      const startY = event.clientY;
      let dragged = false;

      const handlePointerMove = (moveEvent: PointerEvent) => {
        if (!dragged && Math.hypot(moveEvent.clientX - startX, moveEvent.clientY - startY) < 4) {
          return;
        }
        dragged = true;
        const flowPt = screenToFlowPosition({ x: moveEvent.clientX, y: moveEvent.clientY });
        data.onMoveEdge?.(id, relKey, flowPt, false);
      };

      const cleanup = () => {
        window.removeEventListener("pointermove", handlePointerMove);
        window.removeEventListener("pointerup", handlePointerUp);
        window.removeEventListener("pointercancel", handlePointerUp);
        dragCleanupRef.current = null;
      };

      const handlePointerUp = (upEvent: PointerEvent) => {
        cleanup();
        if (dragged) {
          suppressClickRef.current = true;
          const flowPt = screenToFlowPosition({ x: upEvent.clientX, y: upEvent.clientY });
          data.onMoveEdge?.(id, relKey, flowPt, true);
          window.setTimeout(() => {
            suppressClickRef.current = false;
          }, 0);
        }
      };

      dragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", handlePointerMove);
      window.addEventListener("pointerup", handlePointerUp);
      window.addEventListener("pointercancel", handlePointerUp);
    },
    [data, id, relKey, screenToFlowPosition],
  );

  const startEndpointDrag = useCallback(
    (event: React.PointerEvent<Element>, end: "source" | "target") => {
      if (event.button !== 0 || !data?.onMoveEdgeEndpoint) return;
      event.stopPropagation();
      event.preventDefault();
      dragCleanupRef.current?.();

      const nodeId = end === "source" ? source : target;
      const fallbackRect = end === "source" ? data?.sourceRect : data?.targetRect;

      const resolveLiveRect = (): DiagramNodeRect | undefined => {
        const liveNode = getNode(nodeId);
        if (liveNode) {
          const w = liveNode.measured?.width ?? fallbackRect?.width ?? DIAGRAM_NODE_WIDTH;
          const h = liveNode.measured?.height ?? fallbackRect?.height ?? 180;
          return {
            id: nodeId,
            x: liveNode.position.x,
            y: liveNode.position.y,
            width: w,
            height: h,
          };
        }
        return fallbackRect;
      };

      const startX = event.clientX;
      const startY = event.clientY;
      let dragged = false;

      const applyDrag = (clientX: number, clientY: number, commit: boolean) => {
        const rect = resolveLiveRect();
        if (!rect) return;
        const flowPt = screenToFlowPosition({ x: clientX, y: clientY });
        const { side, ratio } = projectPointToNodePerimeter(flowPt, rect);
        data.onMoveEdgeEndpoint?.(id, relKey, end, side, ratio, commit);
      };

      const handlePointerMove = (moveEvent: PointerEvent) => {
        if (!dragged && Math.hypot(moveEvent.clientX - startX, moveEvent.clientY - startY) < 3) {
          return;
        }
        dragged = true;
        applyDrag(moveEvent.clientX, moveEvent.clientY, false);
      };

      const cleanup = () => {
        window.removeEventListener("pointermove", handlePointerMove);
        window.removeEventListener("pointerup", handlePointerUp);
        window.removeEventListener("pointercancel", handlePointerUp);
        dragCleanupRef.current = null;
      };

      const handlePointerUp = (upEvent: PointerEvent) => {
        cleanup();
        if (dragged) {
          suppressClickRef.current = true;
          applyDrag(upEvent.clientX, upEvent.clientY, true);
          window.setTimeout(() => {
            suppressClickRef.current = false;
          }, 0);
        }
      };

      dragCleanupRef.current = cleanup;
      window.addEventListener("pointermove", handlePointerMove);
      window.addEventListener("pointerup", handlePointerUp);
      window.addEventListener("pointercancel", handlePointerUp);
    },
    [data, getNode, id, relKey, screenToFlowPosition, source, target],
  );

  return { startEdgeDrag, startEndpointDrag, suppressClickRef };
}
