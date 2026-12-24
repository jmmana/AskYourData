import type { DiagramNode } from "@warlockcode/warui-core";

/** Nodo sin dibujo propio: solo se ve su tarjeta, pero sigue respondiendo al ratón. */
export const CARD_NODE_STYLE: DiagramNode["style"] = {
  fill: "none",
  stroke: "none",
  hitTestTransparentFill: true,
};
