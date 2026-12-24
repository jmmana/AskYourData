import type { WarDiagramHandle } from "@warlockcode/warui-react";
import type { DiagramPoint } from "@warlockcode/warui-core";
import { useCallback, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { WarCardDiagram } from "@/components/WarCardDiagram";
import { useI18n } from "@/lib/i18n";
import { ResultCard, StepsCard, TableCard } from "./SqlDiagramCards";
import { buildDiagram, joinedColumns, type CardSize } from "./sqlDiagramLayout";
import type { SqlDiagram } from "./types";

/**
 * Diagrama de la consulta generada: cada tabla con solo las columnas que usa, una línea por
 * cada JOIN que sale de la columna exacta y llega a la otra (con la condición completa), y los
 * pasos finales (filtros, agrupación, orden, límite) hasta el resultado. Se ajusta al
 * diálogo, y las tablas se pueden arrastrar.
 */

/** Mide su tarjeta: el alto depende de cuántos renglones ocupan sus etiquetas. */
function Measured({ onSize, children }: { onSize: (size: CardSize) => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const card = ref.current;
    if (!card) return;
    const observer = new ResizeObserver(() => {
      const rows = [...card.querySelectorAll<HTMLElement>("[data-port]")].map((row) => [
        row.dataset.port,
        row.offsetTop + row.offsetHeight / 2,
      ]);
      onSize({ height: card.offsetHeight, rows: Object.fromEntries(rows) });
    });
    observer.observe(card);
    return () => observer.disconnect();
  }, [onSize]);
  return (
    <div ref={ref} className="relative self-start">
      {children}
    </div>
  );
}

function useCardSizes() {
  const [sizes, setSizes] = useState<Record<string, CardSize>>({});
  const listeners = useRef(new Map<string, (size: CardSize) => void>());
  const listenerOf = useCallback((id: string) => {
    const known = listeners.current.get(id);
    if (known) return known;
    const listener = (size: CardSize) => setSizes((prev) => ({ ...prev, [id]: size }));
    listeners.current.set(id, listener);
    return listener;
  }, []);
  return { sizes, listenerOf };
}

/** Resumen en texto para lectores de pantalla: qué tablas, cómo se unen y qué se hace después. */
function describe(diagram: SqlDiagram, t: ReturnType<typeof useI18n>["t"]): string[] {
  const lines = diagram.tables.map((table) =>
    t("chat.sqlDiagram.srTable", {
      table: table.name,
      columns: (table.columns ?? []).map((c) => c.name).join(", "),
    }),
  );
  for (const join of diagram.joins ?? []) {
    lines.push(`${join.kind} JOIN ${join.right_ref} ON ${join.condition}`);
  }
  return lines;
}

const LIMITS = { minZoom: 0.2, maxZoom: 1.5 };

export function SqlDiagramView({ diagram }: { diagram: SqlDiagram }) {
  const { t } = useI18n();
  const diagramRef = useRef<WarDiagramHandle>(null);
  const { sizes, listenerOf } = useCardSizes();
  const [moved, setMoved] = useState<Record<string, DiagramPoint>>({});
  const { nodes, edges } = useMemo(
    () => buildDiagram(diagram, sizes, moved),
    [diagram, sizes, moved],
  );
  const joined = useMemo(() => joinedColumns(diagram), [diagram]);

  // Las tarjetas se miden después de dibujarse: se encuadra otra vez con su alto real.
  useLayoutEffect(() => diagramRef.current?.fitView(), [sizes]);

  const renderCard = (id: string) => {
    if (id === "steps") return <StepsCard diagram={diagram} />;
    if (id === "result") return <ResultCard diagram={diagram} />;
    const table = diagram.tables.find(({ ref }) => id === `t:${ref}`);
    return table && <TableCard table={table} joined={joined.get(table.ref) ?? []} />;
  };

  return (
    <figure className="flex flex-col gap-2">
      <div className="h-[calc(90dvh-14rem)] min-h-64 w-full">
        <WarCardDiagram
          diagramRef={diagramRef}
          label={t("chat.sqlDiagram.tab")}
          nodes={nodes}
          edges={edges}
          {...LIMITS}
          onNodeMove={(id, position) => setMoved((prev) => ({ ...prev, [id]: position }))}
          renderNode={({ id }) => <Measured onSize={listenerOf(id)}>{renderCard(id)}</Measured>}
          renderEdgeLabel={({ id }) => {
            const join = diagram.joins?.find((_, index) => id === `j:${index}`);
            return (
              join && (
                <div className="max-w-32 rounded-md border bg-card px-2 py-1 text-center shadow-sm">
                  <p className="text-[11px] font-semibold text-foreground">{join.kind} JOIN</p>
                  {join.condition && (
                    <p className="break-words font-mono text-[10px] leading-snug text-muted-foreground">
                      ON {join.condition}
                    </p>
                  )}
                </div>
              )
            );
          }}
        />
      </div>
      <figcaption className="sr-only">
        <ul>
          {describe(diagram, t).map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      </figcaption>
    </figure>
  );
}
