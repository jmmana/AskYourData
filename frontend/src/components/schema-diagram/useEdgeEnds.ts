import type { WarDiagramHandle } from "@warlockcode/warui-react";
import type { DiagramConnector, DiagramNode, DiagramPoint } from "@warlockcode/warui-core";
import { useEffect, useRef, useState, type RefObject } from "react";
import type { EdgeSide } from "@/lib/diagramLayout";
import { projectToPerimeter } from "./perimeter";
import type { EdgeEnd } from "./types";

type Ends = Record<EdgeEnd, DiagramPoint>;

interface EdgeEndsOptions {
  diagramRef: RefObject<WarDiagramHandle | null>;
  nodes: DiagramNode[];
  /** La conexión elegida: solo ella muestra sus dos extremos. */
  edge: DiagramConnector | undefined;
  onMove: (end: EdgeEnd, to: { side: EdgeSide; ratio: number }, commit: boolean) => void;
}

/** Los extremos de la conexión elegida: dónde están y cómo se arrastran por el borde de su tabla. */
export function useEdgeEnds({ diagramRef, nodes, edge, onMove }: EdgeEndsOptions) {
  const [ends, setEnds] = useState<Ends | null>(null);
  const stopDrag = useRef<(() => void) | null>(null);
  useEffect(() => () => stopDrag.current?.(), []);

  // Con el lado automático es `war-diagram` quien decide por dónde sale la línea: se le pregunta.
  useEffect(() => {
    const route = edge && diagramRef.current?.getInstance()?.getConnectorRoute(edge.id);
    const inNode = (id: string, { x, y }: DiagramPoint) => {
      const node = nodes.find((item) => item.id === id);
      return { x: x - (node?.x ?? 0), y: y - (node?.y ?? 0) };
    };
    setEnds(
      edge && route
        ? {
            source: inNode(edge.source.nodeId, route.source),
            target: inNode(edge.target.nodeId, route.target),
          }
        : null,
    );
  }, [diagramRef, nodes, edge]);

  const startDrag = (event: React.PointerEvent, end: EdgeEnd) => {
    const rect = nodes.find((node) => node.id === edge?.[end].nodeId);
    if (event.button !== 0 || !rect) return;
    event.preventDefault();
    stopDrag.current?.();
    const { clientX, clientY } = event;
    let moved = false;
    const follow = (next: PointerEvent) => {
      const released = next.type !== "pointermove";
      const at = diagramRef.current?.getInstance()?.clientToModel({ x: next.clientX, y: next.clientY });
      if (released) stopDrag.current?.();
      moved ||= Math.hypot(next.clientX - clientX, next.clientY - clientY) >= 3;
      if (!at || !moved) return;
      onMove(end, projectToPerimeter(at, rect), released);
    };
    const events = ["pointermove", "pointerup", "pointercancel"] as const;
    for (const name of events) window.addEventListener(name, follow);
    stopDrag.current = () => {
      for (const name of events) window.removeEventListener(name, follow);
      stopDrag.current = null;
    };
  };

  return { ends, startDrag };
}
