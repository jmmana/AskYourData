import { EdgeLabelRenderer, getSmoothStepPath, type EdgeProps } from "@xyflow/react";
import { Move } from "lucide-react";
import {
  applyEdgeEndpointSlotOffset,
  buildCustomWaypointEdgePath,
  resolveClearEdgeLabelPosition,
  resolvePerimeterAnchorPoint,
} from "@/lib/diagramExport";
import type { SchemaFlowEdge } from "./types";
import { useEdgeDrag } from "./useEdgeDrag";

export function SchemaDataFlowEdge({
  id,
  source,
  target,
  sourceX,
  sourceY,
  targetX,
  targetY,
  sourcePosition,
  targetPosition,
  data,
  markerEnd,
}: EdgeProps<SchemaFlowEdge>) {
  const edgeIndex = data?.edgeIndex ?? 0;
  const customWaypoint = data?.waypoint ?? null;
  const sourceRect = data?.sourceRect;
  const targetRect = data?.targetRect;

  const effSource =
    data?.sourceRatio != null && sourceRect && data?.sourceSide
      ? resolvePerimeterAnchorPoint(sourceRect, data.sourceSide, data.sourceRatio)
      : {
          ...applyEdgeEndpointSlotOffset(
            { x: sourceX, y: sourceY },
            sourcePosition,
            sourceRect,
            data?.sourceSlotOffset ?? 0,
          ),
          position: sourcePosition,
        };

  const effTarget =
    data?.targetRatio != null && targetRect && data?.targetSide
      ? resolvePerimeterAnchorPoint(targetRect, data.targetSide, data.targetRatio)
      : {
          ...applyEdgeEndpointSlotOffset(
            { x: targetX, y: targetY },
            targetPosition,
            targetRect,
            data?.targetSlotOffset ?? 0,
          ),
          position: targetPosition,
        };

  const [edgePath, labelX, labelY] = customWaypoint
    ? buildCustomWaypointEdgePath({
        sourceX: effSource.x,
        sourceY: effSource.y,
        sourcePosition: effSource.position,
        targetX: effTarget.x,
        targetY: effTarget.y,
        targetPosition: effTarget.position,
        waypoint: customWaypoint,
      })
    : getSmoothStepPath({
        sourceX: effSource.x,
        sourceY: effSource.y,
        sourcePosition: effSource.position,
        targetX: effTarget.x,
        targetY: effTarget.y,
        targetPosition: effTarget.position,
        borderRadius: 16,
        offset: 22 + (edgeIndex % 3) * 10,
      });

  const sourceColor = data?.sourceColor ?? "#2563EB";
  const targetColor = data?.targetColor ?? "#DC2626";
  const isRelated = data?.isRelated ?? false;
  const isSelected = data?.isSelected ?? false;
  const dimmed = data?.dimmed ?? false;
  const animatedFlow = data?.animatedFlow ?? true;
  const isDark = data?.isDark ?? false;
  const relKey = data?.relKey ?? id;

  const labelPos = customWaypoint
    ? { x: labelX, y: labelY }
    : data?.labelText
      ? resolveClearEdgeLabelPosition({
          edgePath,
          defaultX: labelX,
          defaultY: labelY,
          sourceX: effSource.x,
          sourceY: effSource.y,
          targetX: effTarget.x,
          targetY: effTarget.y,
          labelText: data.labelText,
          obstacles: data.nodeRects ?? [],
        })
      : { x: labelX, y: labelY };

  const { startEdgeDrag, startEndpointDrag, suppressClickRef } = useEdgeDrag({
    id,
    source,
    target,
    relKey,
    data,
  });

  const safeId = id.replace(/[^a-zA-Z0-9_-]/g, "_");
  const gradId = `edge-grad-${safeId}`;
  const pathId = `edge-path-${safeId}`;
  const strokeWidth = isSelected ? 3.4 : isRelated ? 3 : 2.2;
  const opacity = dimmed ? 0.2 : 0.96;

  return (
    <>
      <defs>
        <linearGradient
          id={gradId}
          gradientUnits="userSpaceOnUse"
          x1={effSource.x}
          y1={effSource.y}
          x2={effTarget.x}
          y2={effTarget.y}
        >
          <stop offset="0%" stopColor={sourceColor} />
          <stop offset="48%" stopColor={sourceColor} />
          <stop offset="52%" stopColor={targetColor} />
          <stop offset="100%" stopColor={targetColor} />
        </linearGradient>
      </defs>

      <g style={{ opacity }}>
        {/* Área interactiva ampliada: clic para seleccionar o arrastre directo para mover la línea */}
        <path
          d={edgePath}
          fill="none"
          stroke="transparent"
          strokeWidth={24}
          onPointerDown={startEdgeDrag}
          onClick={(event) => {
            if (suppressClickRef.current) {
              event.stopPropagation();
              event.preventDefault();
            }
          }}
          className={`nodrag nopan ${
            isSelected ? "cursor-grab active:cursor-grabbing" : "cursor-pointer"
          }`}
        />

        {/* Halo sutil de la conexión */}
        <path
          d={edgePath}
          fill="none"
          stroke={`url(#${gradId})`}
          strokeWidth={isSelected ? 9 : isRelated ? 7.5 : 5}
          strokeOpacity={isSelected ? 0.28 : isRelated ? 0.2 : 0.1}
          strokeLinecap="round"
        />

        {/* Trazo principal: sale con color de la tabla origen y cambia al color de la tabla destino */}
        <path
          id={pathId}
          d={edgePath}
          fill="none"
          stroke={`url(#${gradId})`}
          strokeWidth={strokeWidth}
          strokeLinecap="round"
          strokeDasharray={animatedFlow ? "9 5" : undefined}
          markerEnd={markerEnd}
          className={animatedFlow && !dimmed ? "animate-er-flow" : undefined}
        />

        {/* Paquetes de datos en movimiento desde el color origen hacia el destino */}
        {animatedFlow && !dimmed && (
          <>
            <circle r={isRelated || isSelected ? 4.5 : 3.7} fill={sourceColor} stroke="#FFFFFF" strokeWidth={1.2}>
              <animateMotion dur="2.4s" repeatCount="indefinite" rotate="auto">
                <mpath href={`#${pathId}`} />
              </animateMotion>
            </circle>
            <circle r={isRelated || isSelected ? 3.5 : 2.8} fill={targetColor} stroke="#FFFFFF" strokeWidth={1}>
              <animateMotion dur="2.4s" begin="1.2s" repeatCount="indefinite" rotate="auto">
                <mpath href={`#${pathId}`} />
              </animateMotion>
            </circle>
          </>
        )}
      </g>

      {(data?.labelText || isSelected) && (
        <EdgeLabelRenderer>
          <div
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${labelPos.x}px,${labelPos.y}px)`,
              pointerEvents: "all",
              zIndex: isSelected || isRelated ? 20 : 10,
              opacity: dimmed ? 0.28 : 1,
            }}
            className="nodrag nopan flex flex-col items-center gap-1"
          >
            {data?.labelText && (
              <button
                type="button"
                onPointerDown={startEdgeDrag}
                onClick={(event) => {
                  event.stopPropagation();
                  if (suppressClickRef.current) return;
                  data?.onSelectEdge?.(id);
                }}
                style={{
                  borderColor: isSelected || isRelated ? targetColor : undefined,
                }}
                className={`nodrag nopan inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold shadow-xs transition-all hover:scale-105 ${
                  isSelected
                    ? "cursor-grab ring-2 ring-indigo-500/70 active:cursor-grabbing"
                    : "cursor-pointer"
                } ${
                  isDark
                    ? "border-slate-700 bg-slate-900/95 text-slate-200"
                    : "border-slate-200 bg-white/95 text-slate-700"
                }`}
              >
                <span
                  className="inline-block size-2 rounded-full"
                  style={{ backgroundColor: sourceColor }}
                  aria-hidden
                />
                <span>{data.labelText}</span>
                <span
                  className="inline-block size-2 rounded-full"
                  style={{ backgroundColor: targetColor }}
                  aria-hidden
                />
              </button>
            )}

            {isSelected && (
              <button
                type="button"
                aria-label={data?.dragHandleLabel ?? id}
                title={data?.dragHandleLabel ?? id}
                onPointerDown={startEdgeDrag}
                onClick={(event) => {
                  event.stopPropagation();
                }}
                className="nodrag nopan inline-flex size-6 cursor-grab items-center justify-center rounded-full border-2 border-[#4F46E5] bg-card text-[#4F46E5] shadow-md transition-transform hover:scale-110 active:cursor-grabbing dark:border-cyan-400 dark:text-cyan-300"
              >
                <Move className="size-3" aria-hidden />
              </button>
            )}
          </div>
        </EdgeLabelRenderer>
      )}

      {isSelected && (
        <EdgeLabelRenderer>
          <button
            type="button"
            aria-label={data?.dragSourceLabel ?? id}
            title={data?.dragSourceLabel ?? id}
            onPointerDown={(event) => startEndpointDrag(event, "source")}
            onClick={(event) => event.stopPropagation()}
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${effSource.x}px,${effSource.y}px)`,
              pointerEvents: "all",
              zIndex: 25,
              backgroundColor: sourceColor,
            }}
            className="nodrag nopan inline-flex size-4 cursor-grab items-center justify-center rounded-full border-2 border-white shadow-md ring-2 ring-[#4F46E5]/70 transition-transform hover:scale-125 active:cursor-grabbing dark:border-slate-950 dark:ring-cyan-400/80"
          />
          <button
            type="button"
            aria-label={data?.dragTargetLabel ?? id}
            title={data?.dragTargetLabel ?? id}
            onPointerDown={(event) => startEndpointDrag(event, "target")}
            onClick={(event) => event.stopPropagation()}
            style={{
              position: "absolute",
              transform: `translate(-50%, -50%) translate(${effTarget.x}px,${effTarget.y}px)`,
              pointerEvents: "all",
              zIndex: 25,
              backgroundColor: targetColor,
            }}
            className="nodrag nopan inline-flex size-4 cursor-grab items-center justify-center rounded-full border-2 border-white shadow-md ring-2 ring-[#4F46E5]/70 transition-transform hover:scale-125 active:cursor-grabbing dark:border-slate-950 dark:ring-cyan-400/80"
          />
        </EdgeLabelRenderer>
      )}
    </>
  );
}
