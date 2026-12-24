import type { WarDiagram } from "@warlockcode/warui";
import type { DiagramConnector, DiagramNode } from "@warlockcode/warui-core";
import { getDiagramPointAlongRoute } from "@warlockcode/warui-core/diagram/edges";
import type { ExportableEdge, ExportableNode } from "@/lib/diagramExport";
import { shownColumns } from "./buildCards";
import { CARD_INSET } from "./cardSize";
import type { EdgeLabelData, TableCardData } from "./types";

const PLACES = [0.5, 0.35, 0.65, 0.2, 0.8, 0.1, 0.9];
const CLEARANCE = 12;

/** Lo que se ve en pantalla, con la forma que necesita el exportador de PNG. */
export function toExportItems(
  host: WarDiagram,
  nodes: DiagramNode[],
  edges: DiagramConnector[],
  cards: Map<string, TableCardData>,
  labels: Map<string, EdgeLabelData>,
): { nodes: ExportableNode[]; edges: ExportableEdge[] } {
  const isFree = ({ x, y }: { x: number; y: number }) =>
    nodes.every(
      (node) =>
        x < node.x - CLEARANCE ||
        x > node.x + node.width + CLEARANCE ||
        y < node.y - CLEARANCE ||
        y > node.y + node.height + CLEARANCE,
    );
  return {
    nodes: nodes.flatMap((node) => {
      const card = cards.get(node.id);
      return card
        ? {
            ...card,
            x: node.x + CARD_INSET,
            y: node.y + CARD_INSET,
            width: node.width - 2 * CARD_INSET,
            height: node.height - 2 * CARD_INSET,
            totalColumns: card.columns.length,
            columns: shownColumns(card),
          }
        : [];
    }),
    // La ruta es la misma que dibuja `war-diagram`, con los puntos que haya movido la persona.
    edges: edges.flatMap(({ id }) => {
      const route = host.getConnectorRoute(id);
      const label = labels.get(id);
      if (!route || !label) return [];
      const places = PLACES.map((fraction) => getDiagramPointAlongRoute(route, fraction));
      return {
        path: route.path,
        source: route.source,
        target: route.target,
        sourceColor: label.sourceColor,
        targetColor: label.targetColor,
        labelText: label.text,
        labelAt: places.find(isFree) ?? places[0]!,
      };
    }),
  };
}
