import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import {
  readStoredLayout,
  writeStoredLayout,
  type EdgeSide,
  type EdgeSidePreference,
  type LayoutMode,
} from "@/lib/diagramLayout";
import type { EdgeSideChoice, PointMap } from "./types";

interface EdgeRoutingOptions {
  resolvedStorageKey: string;
  layoutMode: LayoutMode;
  positionsRef: RefObject<PointMap>;
  setSelectedEdgeId: Dispatch<SetStateAction<string | null>>;
}

export type EdgeRouting = ReturnType<typeof useEdgeRouting>;

/** Rutas elegidas a mano: por qué lado sale cada conexión y por dónde pasa. */
export function useEdgeRouting({
  resolvedStorageKey,
  layoutMode,
  positionsRef,
  setSelectedEdgeId,
}: EdgeRoutingOptions) {
  const [edgeSideOverrides, setEdgeSideOverrides] = useState<Record<string, EdgeSidePreference>>(
    () => readStoredLayout(resolvedStorageKey)?.edgeSides ?? {},
  );
  const [edgeWaypoints, setEdgeWaypoints] = useState<Record<string, { x: number; y: number }>>(
    () => readStoredLayout(resolvedStorageKey)?.edgeWaypoints ?? {},
  );
  const edgeSideOverridesRef = useRef<Record<string, EdgeSidePreference>>({});
  const edgeWaypointsRef = useRef<Record<string, { x: number; y: number }>>({});
  useEffect(() => {
    edgeSideOverridesRef.current = edgeSideOverrides;
  }, [edgeSideOverrides]);
  useEffect(() => {
    edgeWaypointsRef.current = edgeWaypoints;
  }, [edgeWaypoints]);

  const handleMoveEdge = useCallback(
    (edgeId: string, relKey: string, point: { x: number; y: number }, commit: boolean) => {
      const rounded = { x: Math.round(point.x), y: Math.round(point.y) };
      const nextWaypoints = { ...edgeWaypointsRef.current, [relKey]: rounded };
      edgeWaypointsRef.current = nextWaypoints;
      setSelectedEdgeId(edgeId);
      setEdgeWaypoints(nextWaypoints);
      if (commit) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: edgeSideOverridesRef.current,
          edgeWaypoints: nextWaypoints,
        });
      }
    },
    [resolvedStorageKey, layoutMode, positionsRef, setSelectedEdgeId],
  );

  const handleMoveEdgeEndpoint = useCallback(
    (
      edgeId: string,
      relKey: string,
      end: "source" | "target",
      side: EdgeSide,
      ratio: number,
      commit: boolean,
    ) => {
      const current = edgeSideOverridesRef.current[relKey] ?? {};
      const nextPref: EdgeSidePreference = {
        ...current,
        ...(end === "source"
          ? { sourceSide: side, sourceRatio: ratio }
          : { targetSide: side, targetRatio: ratio }),
      };
      const nextSides = { ...edgeSideOverridesRef.current, [relKey]: nextPref };
      edgeSideOverridesRef.current = nextSides;
      setSelectedEdgeId(edgeId);
      setEdgeSideOverrides(nextSides);
      if (commit) {
        writeStoredLayout(resolvedStorageKey, {
          layoutMode,
          positions: { ...positionsRef.current },
          edgeSides: nextSides,
          edgeWaypoints: edgeWaypointsRef.current,
        });
      }
    },
    [resolvedStorageKey, layoutMode, positionsRef, setSelectedEdgeId],
  );

  const handleUpdateEdgeSide = (
    relKey: string,
    end: "sourceSide" | "targetSide",
    choice: EdgeSideChoice,
  ) => {
    const current = edgeSideOverridesRef.current[relKey] ?? {};
    const nextPref: EdgeSidePreference = { ...current };
    const ratioKey = end === "sourceSide" ? "sourceRatio" : "targetRatio";
    delete nextPref[ratioKey];
    if (choice === "auto") {
      delete nextPref[end];
    } else {
      nextPref[end] = choice;
    }
    const nextMap = { ...edgeSideOverridesRef.current };
    if (
      !nextPref.sourceSide &&
      !nextPref.targetSide &&
      nextPref.sourceRatio == null &&
      nextPref.targetRatio == null
    ) {
      delete nextMap[relKey];
    } else {
      nextMap[relKey] = nextPref;
    }
    edgeSideOverridesRef.current = nextMap;
    setEdgeSideOverrides(nextMap);
    writeStoredLayout(resolvedStorageKey, {
      layoutMode,
      positions: { ...positionsRef.current },
      edgeSides: nextMap,
      edgeWaypoints: { ...edgeWaypointsRef.current },
    });
  };

  const handleResetEdgeWaypoint = useCallback(
    (relKey: string) => {
      const nextWaypoints = { ...edgeWaypointsRef.current };
      delete nextWaypoints[relKey];
      edgeWaypointsRef.current = nextWaypoints;
      setEdgeWaypoints(nextWaypoints);

      const currentSidePref = edgeSideOverridesRef.current[relKey];
      let nextSides = edgeSideOverridesRef.current;
      if (currentSidePref && (currentSidePref.sourceRatio != null || currentSidePref.targetRatio != null)) {
        const cleaned: EdgeSidePreference = { ...currentSidePref };
        delete cleaned.sourceRatio;
        delete cleaned.targetRatio;
        nextSides = { ...edgeSideOverridesRef.current };
        if (!cleaned.sourceSide && !cleaned.targetSide) {
          delete nextSides[relKey];
        } else {
          nextSides[relKey] = cleaned;
        }
        edgeSideOverridesRef.current = nextSides;
        setEdgeSideOverrides(nextSides);
      }

      writeStoredLayout(resolvedStorageKey, {
        layoutMode,
        positions: { ...positionsRef.current },
        edgeSides: nextSides,
        edgeWaypoints: nextWaypoints,
      });
    },
    [resolvedStorageKey, layoutMode, positionsRef],
  );

  const clearRouting = () => {
    edgeSideOverridesRef.current = {};
    setEdgeSideOverrides({});
    edgeWaypointsRef.current = {};
    setEdgeWaypoints({});
  };

  return {
    edgeSideOverrides,
    edgeWaypoints,
    edgeSideOverridesRef,
    edgeWaypointsRef,
    handleMoveEdge,
    handleMoveEdgeEndpoint,
    handleUpdateEdgeSide,
    handleResetEdgeWaypoint,
    clearRouting,
  };
}
