import "@xyflow/react/dist/style.css";
import {
  Background,
  BackgroundVariant,
  BaseEdge,
  Controls,
  EdgeLabelRenderer,
  getBezierPath,
  Handle,
  Position,
  ReactFlow,
  type Edge,
  type EdgeProps,
  type Node,
  type NodeProps,
  useNodesState,
} from "@xyflow/react";
import { Calendar, Database, Filter, Hash, KeyRound, ListOrdered, Sigma, Table2, Type } from "lucide-react";
import { useEffect, useMemo } from "react";
import { useI18n, type TranslationKey } from "@/lib/i18n";
import { buildDiagram, GAP, STEP_WIDTH, TABLE_WIDTH } from "./sqlDiagramLayout";
import type { ColumnUse, DiagramColumn, DiagramTable, SqlDiagram } from "./types";

/**
 * Diagrama de la consulta generada: cada tabla con solo las columnas que usa, una línea por
 * cada JOIN que sale de la columna exacta y llega a la otra (con la condición completa), y los
 * pasos finales (filtros, agrupación, orden, límite) hasta el resultado. Se ajusta al
 * diálogo, y las tablas se pueden arrastrar.
 */


const USE_LABEL: Record<Exclude<ColumnUse, "aggregate">, TranslationKey> = {
  select: "chat.sqlDiagram.use.select",
  join: "chat.sqlDiagram.use.join",
  filter: "chat.sqlDiagram.use.filter",
  group: "chat.sqlDiagram.use.group",
  order: "chat.sqlDiagram.use.order",
};

type TableNode = Node<{ table: DiagramTable; joined: string[] }, "table">;
type StepsNode = Node<{ diagram: SqlDiagram }, "steps">;
type ResultNode = Node<{ diagram: SqlDiagram }, "result">;
type JoinEdge = Edge<{ kind: string; condition: string }, "join">;

function ColumnIcon({ column }: { column: DiagramColumn }) {
  const type = (column.type ?? "").toLowerCase();
  const className = "size-3.5 shrink-0";
  if (column.key) return <KeyRound aria-hidden className={`${className} text-amber-500`} />;
  if (column.aggregate) return <Sigma aria-hidden className={`${className} text-primary`} />;
  if (/date|time/.test(type)) return <Calendar aria-hidden className={`${className} text-muted-foreground`} />;
  if (/int|num|dec|real|float|double|money/.test(type))
    return <Hash aria-hidden className={`${className} text-muted-foreground`} />;
  return <Type aria-hidden className={`${className} text-muted-foreground`} />;
}

const hiddenHandle = "!size-2 !min-h-0 !min-w-0 !border-0 !bg-transparent";
const joinHandle = "!size-2.5 !border-2 !border-card !bg-primary";

function TableCard({ data }: NodeProps<TableNode>) {
  const { t } = useI18n();
  const { table, joined } = data;
  return (
    <div
      className="rounded-xl border bg-card text-card-foreground shadow-sm"
      style={{ width: TABLE_WIDTH }}
    >
      <div className="relative flex items-center gap-2 rounded-t-xl border-b bg-muted/60 px-3 py-2">
        <Database aria-hidden className="size-4 shrink-0 text-primary" />
        <span className="min-w-0 truncate text-sm font-semibold">{table.name}</span>
        {table.alias && (
          <span className="shrink-0 font-mono text-xs text-muted-foreground">AS {table.alias}</span>
        )}
        <Handle type="target" position={Position.Left} id="t:l" className={hiddenHandle} isConnectable={false} />
        <Handle type="source" position={Position.Right} id="t:r" className={hiddenHandle} isConnectable={false} />
      </div>
      <ul>
        {(table.columns ?? []).map((column) => {
          const isJoined = joined.includes(column.name);
          const chips = (column.uses ?? []).filter(
            (use): use is Exclude<ColumnUse, "aggregate"> => use !== "aggregate" && use !== "select",
          );
          return (
            <li
              key={column.name}
              className={`relative flex flex-col gap-1 border-b px-3 py-1.5 last:border-0 ${
                isJoined ? "bg-primary/5" : ""
              }`}
            >
              <div className="flex items-center gap-2 font-mono text-xs">
                <ColumnIcon column={column} />
                <span className={`min-w-0 truncate ${column.key ? "font-semibold" : ""}`}>{column.name}</span>
                {column.type && (
                  <span className="ml-auto shrink-0 text-[11px] text-muted-foreground">{column.type}</span>
                )}
              </div>
              {(column.aggregate || column.alias || chips.length > 0) && (
                <div className="flex flex-wrap gap-1 pl-5">
                  {column.aggregate ? (
                    <span className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] text-foreground">
                      {column.aggregate}() → {column.alias ?? column.name}
                    </span>
                  ) : (
                    column.alias && (
                      <span className="rounded bg-primary/10 px-1.5 py-0.5 font-mono text-[10px] text-foreground">
                        AS {column.alias}
                      </span>
                    )
                  )}
                  {chips.map((use) => (
                    <span
                      key={use}
                      className="rounded border px-1.5 py-0.5 text-[10px] text-muted-foreground"
                    >
                      {t(USE_LABEL[use])}
                    </span>
                  ))}
                </div>
              )}
              <Handle
                type="target"
                position={Position.Left}
                id={`${column.name}:l`}
                className={isJoined ? joinHandle : hiddenHandle}
                isConnectable={false}
              />
              <Handle
                type="source"
                position={Position.Right}
                id={`${column.name}:r`}
                className={isJoined ? joinHandle : hiddenHandle}
                isConnectable={false}
              />
            </li>
          );
        })}
      </ul>
      {(table.other_columns ?? 0) > 0 && (
        <p className="border-t px-3 py-1.5 text-[11px] text-muted-foreground">
          {t("chat.sqlDiagram.unused", { count: table.other_columns ?? 0 })}
        </p>
      )}
    </div>
  );
}

function Section({ icon, title, items }: { icon: React.ReactNode; title: string; items: string[] }) {
  if (items.length === 0) return null;
  return (
    <div className="flex flex-col gap-1">
      <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-muted-foreground">
        {icon}
        {title}
      </p>
      <ul className="flex flex-col gap-0.5">
        {items.map((item) => (
          <li key={item} className="break-words font-mono text-xs">
            {item}
          </li>
        ))}
      </ul>
    </div>
  );
}

function StepsCard({ data }: NodeProps<StepsNode>) {
  const { t } = useI18n();
  const { diagram } = data;
  return (
    <div
      className="flex flex-col gap-2.5 rounded-xl border bg-card p-3 text-card-foreground shadow-sm"
      style={{ width: STEP_WIDTH }}
    >
      <Handle type="target" position={Position.Left} id="in" className={hiddenHandle} isConnectable={false} />
      <p className="text-sm font-semibold">{t("chat.sqlDiagram.steps")}</p>
      <Section
        icon={<Filter aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.filters")}
        items={diagram.filters ?? []}
      />
      <Section
        icon={<Table2 aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.groupBy")}
        items={diagram.group_by ?? []}
      />
      <Section
        icon={<ListOrdered aria-hidden className="size-3" />}
        title={t("chat.sqlDiagram.orderBy")}
        items={diagram.order_by ?? []}
      />
      {diagram.limit != null && (
        <p className="text-xs">
          <span className="font-semibold">{t("chat.sqlDiagram.limit")}:</span>{" "}
          {t("chat.sqlDiagram.limitRows", { count: diagram.limit })}
        </p>
      )}
      <Handle type="source" position={Position.Right} id="out" className={hiddenHandle} isConnectable={false} />
    </div>
  );
}

function ResultCard({ data }: NodeProps<ResultNode>) {
  const { t } = useI18n();
  const outputs = data.diagram.outputs ?? [];
  return (
    <div
      className="flex flex-col gap-2 rounded-xl border-2 border-primary/40 bg-card p-3 text-card-foreground shadow-sm"
      style={{ width: STEP_WIDTH - 20 }}
    >
      <Handle type="target" position={Position.Left} id="in" className={hiddenHandle} isConnectable={false} />
      <p className="flex items-center gap-1.5 text-sm font-semibold">
        <Table2 aria-hidden className="size-4 text-primary" />
        {t("chat.sqlDiagram.result")}
      </p>
      <ul className="flex flex-col gap-1">
        {outputs.map((output) => (
          <li key={output.name} className="flex flex-col">
            <span className="break-words text-xs font-medium">{output.name}</span>
            {output.expression !== output.name && (
              <span className="break-words font-mono text-[10px] text-muted-foreground">
                ← {output.expression}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

function JoinLine(props: EdgeProps<JoinEdge>) {
  const [path, labelX, labelY] = getBezierPath(props);
  return (
    <>
      <BaseEdge
        id={props.id}
        path={path}
        markerEnd={props.markerEnd}
        style={{ stroke: "var(--primary)", strokeWidth: 2 }}
      />
      <EdgeLabelRenderer>
        <div
          className="nodrag nopan pointer-events-auto absolute rounded-md border bg-card px-2 py-1 text-center shadow-sm"
          style={{
            transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
            maxWidth: GAP - 16,
          }}
        >
          <p className="text-[11px] font-semibold text-foreground">{props.data?.kind} JOIN</p>
          {props.data?.condition && (
            <p className="break-words font-mono text-[10px] leading-snug text-muted-foreground">
              ON {props.data.condition}
            </p>
          )}
        </div>
      </EdgeLabelRenderer>
    </>
  );
}

const nodeTypes = { table: TableCard, steps: StepsCard, result: ResultCard };
const edgeTypes = { join: JoinLine };
const FIT = { padding: 0.06, maxZoom: 1.1 };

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

export function SqlDiagramView({ diagram }: { diagram: SqlDiagram }) {
  const { t } = useI18n();
  const { nodes: initialNodes, edges } = useMemo(() => buildDiagram(diagram), [diagram]);
  // Sin guardar los cambios, React Flow no mueve la tabla que se arrastra.
  const [nodes, setNodes, onNodesChange] = useNodesState(initialNodes);
  useEffect(() => setNodes(initialNodes), [initialNodes, setNodes]);
  return (
    <figure className="flex flex-col gap-2">
      <div
        className="h-[calc(90dvh-14rem)] min-h-64 w-full overflow-hidden rounded-lg border bg-background"
        aria-hidden
      >
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          nodesConnectable={false}
          elementsSelectable={false}
          // La propiedad `fitView` ajusta la vista inicial sin margen: las tablas quedan al borde.
          onInit={(flow) => void flow.fitView(FIT)}
          minZoom={0.2}
          maxZoom={1.5}
          proOptions={{ hideAttribution: true }}
        >
          <Background variant={BackgroundVariant.Dots} gap={18} size={1} />
          <Controls showInteractive={false} fitViewOptions={FIT} />
        </ReactFlow>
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
