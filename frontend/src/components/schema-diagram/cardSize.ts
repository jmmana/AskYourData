/** Medidas de la tarjeta de una tabla: las usan la pantalla, las líneas y la imagen exportada. */
export const CARD_WIDTH = 288;
export const ROW_HEIGHT = 28;
export const MAX_COLLAPSED_COLUMNS = 11;
/** Aire que `war-diagram` deja entre el nodo y la tarjeta. */
export const CARD_INSET = 3;
const BORDER = 1;
export const FOOTER_HEIGHT = 30;

export const headerHeight = (hasDescription: boolean) => (hasDescription ? 64 : 44);

/** Alto del nodo de una tabla con esa cantidad de columnas, abierta o recogida. */
export function cardHeight(columnCount: number, hasDescription: boolean, expanded = false): number {
  const folds = columnCount > MAX_COLLAPSED_COLUMNS;
  const shown = folds && !expanded ? MAX_COLLAPSED_COLUMNS : columnCount;
  return (
    2 * (CARD_INSET + BORDER) +
    headerHeight(hasDescription) +
    shown * ROW_HEIGHT +
    (folds ? FOOTER_HEIGHT : 0)
  );
}

/** Altura, dentro del nodo, a la que sale una línea: el centro de su renglón o la cabecera. */
export function rowCenter(index: number, shown: number, hasDescription: boolean): number {
  const top = CARD_INSET + BORDER + headerHeight(hasDescription);
  if (index < 0) return CARD_INSET + 22;
  // Una columna recogida sale del renglón «Ver más».
  return index < shown ? top + index * ROW_HEIGHT + ROW_HEIGHT / 2 : top + shown * ROW_HEIGHT + FOOTER_HEIGHT / 2;
}
