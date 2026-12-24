import { WarDiagram, type WarDiagramHandle, type WarDiagramPanels } from "@warlockcode/warui-react";
import type { DiagramConnector, DiagramNode, DiagramPoint } from "@warlockcode/warui-core";
import { useEffect, type ReactNode, type RefObject } from "react";
import { useI18n } from "@/lib/i18n";

interface WarCardDiagramProps {
  diagramRef: RefObject<WarDiagramHandle | null>;
  label: string;
  nodes: DiagramNode[];
  edges: DiagramConnector[];
  /** Tarjeta que se dibuja sobre cada nodo; los clics atraviesan todo lo que no sea un botón. */
  renderNode: (node: { id: string }) => ReactNode;
  renderEdgeLabel: (edge: DiagramConnector) => ReactNode;
  panels?: WarDiagramPanels;
  minimap?: boolean;
  minZoom: number;
  maxZoom: number;
  /** Sin esto las líneas no se pueden elegir ni mover. */
  editing?: {
    selectedNodes: string[];
    selectedEdges: string[];
    onNodeClick: (id: string) => void;
    onEdgeClick: (id: string) => void;
    onClear: () => void;
    onRouteChange: (id: string, points: DiagramPoint[]) => void;
  };
  onNodeMove: (id: string, position: DiagramPoint) => void;
}

const NONE: string[] = [];
/** El panel de la línea ya ofrece «Centrar línea»; el botón propio de WarUI tapaba la etiqueta. */
const NO_RESET_BUTTON = { "waypoint.reset": "" };
/** Aquí se mueven y se eligen tablas; quitarlas o cambiarlas es cosa del modelo. */
const allowOnlyMoving = ({ action }: { action: string }) => action === "move" || action === "select";

/** `war-diagram` de WarUI con tarjetas de React: lienzo, líneas, arrastre, zoom y minimapa. */
export function WarCardDiagram({
  diagramRef,
  label,
  nodes,
  edges,
  renderNode,
  renderEdgeLabel,
  panels,
  minimap = false,
  minZoom,
  maxZoom,
  editing,
  onNodeMove,
}: WarCardDiagramProps) {
  const { locale } = useI18n();

  // Guarda del adaptador: la rueda sobre un botón de la tarjeta no llega al lienzo, que está debajo.
  useEffect(() => {
    const host = diagramRef.current?.getInstance();
    if (!host) return;
    const zoomFromCard = (event: WheelEvent) => {
      const at = host.clientToModel({ x: event.clientX, y: event.clientY });
      if (event.target === host || !at) return;
      event.preventDefault();
      const { x, y, zoom } = host.viewport;
      host.zoomAt(
        zoom * Math.exp(-event.deltaY * host.wheelZoomSensitivity),
        at.x * zoom + x,
        at.y * zoom + y,
      );
    };
    host.addEventListener("wheel", zoomFromCard, { passive: false });
    return () => host.removeEventListener("wheel", zoomFromCard);
  }, [diagramRef]);

  return (
    <div
      className="size-full"
      onKeyDownCapture={(event) => {
        // Guarda del adaptador: Ctrl+V, Ctrl+Z y compañía editarían el diagrama sin guardarlo.
        if (event.ctrlKey || event.metaKey) event.stopPropagation();
      }}
    >
      <WarDiagram
        ref={diagramRef}
        className="block size-full text-xs"
        label={label}
        locale={locale}
        messages={NO_RESET_BUTTON}
        nodes={nodes}
        edges={edges}
        renderNode={renderNode}
        renderEdgeLabel={renderEdgeLabel}
        panels={panels}
        toolbar="view"
        showScrollbars={false}
        showMinimap={minimap}
        fitOnLoad
        minZoom={minZoom}
        maxZoom={maxZoom}
        connectorHitWidth={24}
        selectionMode={editing ? "single" : "none"}
        connectorsSelectable={Boolean(editing)}
        connectorEditing={Boolean(editing)}
        editPolicy={allowOnlyMoving}
        selectedIds={editing?.selectedNodes ?? NONE}
        selectedConnectorIds={editing?.selectedEdges ?? NONE}
        onItemClick={(event: CustomEvent<{ nodeId?: string }>) => {
          if (event.detail.nodeId) editing?.onNodeClick(event.detail.nodeId);
        }}
        onConnectorClick={(event: CustomEvent<{ id: string }>) =>
          editing?.onEdgeClick(event.detail.id)
        }
        onSelectionChange={(event: CustomEvent<{ current: string[]; source: string }>) => {
          if (event.detail.source === "user" && event.detail.current.length === 0)
            editing?.onClear();
        }}
        onConnectorRouteChange={(event: CustomEvent<{ id: string; points: DiagramPoint[] }>) =>
          editing?.onRouteChange(event.detail.id, event.detail.points)
        }
        onNodeMove={(event: CustomEvent<{ id: string; node: DiagramPoint }>) => {
          const { x, y } = event.detail.node;
          onNodeMove(event.detail.id, { x: Math.round(x), y: Math.round(y) });
        }}
      />
    </div>
  );
}
