import type { DiagramPoint } from "@warlockcode/warui-core";
import { useCallback, useRef, useState } from "react";
import {
  readStoredLayout,
  writeStoredLayout,
  type EdgeSide,
  type EdgeSidePreference,
  type LayoutMode,
  type StoredDiagramLayout,
} from "@/lib/diagramLayout";
import type { EdgeEnd, EdgeSideChoice } from "./types";

const without = <T,>(record: Record<string, T> | undefined, key: string) =>
  Object.fromEntries(Object.entries(record ?? {}).filter(([name]) => name !== key));

/** Disposición del diagrama en este navegador: dónde está cada tabla y por dónde va cada línea. */
export function useDiagramLayout(storageKey: string) {
  const [layout, setLayout] = useState<StoredDiagramLayout>(
    () => readStoredLayout(storageKey) ?? {},
  );
  const latest = useRef(layout);

  /** `commit` en falso solo lo dibuja: se guarda al soltar. */
  const change = useCallback(
    (next: StoredDiagramLayout, commit = true) => {
      latest.current = { ...latest.current, ...next };
      setLayout(latest.current);
      if (commit) writeStoredLayout(storageKey, latest.current);
    },
    [storageKey],
  );

  const setSides = useCallback(
    (relKey: string, pref: EdgeSidePreference, commit?: boolean) => {
      const others = without(latest.current.edgeSides, relKey);
      const isEmpty = Object.keys(pref).length === 0;
      change({ edgeSides: isEmpty ? others : { ...others, [relKey]: pref } }, commit);
    },
    [change],
  );

  /** Un extremo arrastrado a un punto concreto del borde de su tabla. */
  const moveEnd = useCallback(
    (relKey: string, end: EdgeEnd, to: { side: EdgeSide; ratio: number }, commit: boolean) =>
      setSides(
        relKey,
        {
          ...latest.current.edgeSides?.[relKey],
          ...(end === "source"
            ? { sourceSide: to.side, sourceRatio: to.ratio }
            : { targetSide: to.side, targetRatio: to.ratio }),
        },
        commit,
      ),
    [setSides],
  );

  const chooseSide = (relKey: string, end: EdgeEnd, choice: EdgeSideChoice) => {
    const pref = { ...latest.current.edgeSides?.[relKey] };
    delete pref[`${end}Ratio`];
    if (choice === "auto") delete pref[`${end}Side`];
    else pref[`${end}Side`] = choice;
    setSides(relKey, pref);
  };

  const setRoute = (relKey: string, points: DiagramPoint[]) => {
    const others = without(latest.current.edgeWaypoints, relKey);
    change({ edgeWaypoints: points.length > 0 ? { ...others, [relKey]: points } : others });
  };

  /** Quita los puntos arrastrados; los lados elegidos en la barra se conservan. */
  const resetRoute = (relKey: string) => {
    const pref = { ...latest.current.edgeSides?.[relKey] };
    delete pref.sourceRatio;
    delete pref.targetRatio;
    setSides(relKey, pref, false);
    setRoute(relKey, []);
  };

  const reset = (layoutMode: LayoutMode) =>
    change({ layoutMode, positions: {}, edgeSides: {}, edgeWaypoints: {} });

  return { layout, change, moveEnd, chooseSide, setRoute, resetRoute, reset };
}
