import { act, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { WarDiagram } from "@warlockcode/warui";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SchemaFlowDiagram } from "./SchemaFlowDiagram";
import type { SchemaFlowProps } from "./schema-diagram/types";

const tables = [
  {
    name: "facturas",
    description: "Encabezado de facturas",
    primary_key: ["id"],
    columns: [
      { name: "id", type: "integer", role: "id" },
      { name: "sucursal_id", type: "integer", role: "id" },
      {
        name: "total",
        type: "numeric(14,2)",
        role: "measure",
        description: "Importe neto pagado en la factura",
      },
    ],
  },
  {
    name: "sucursales",
    description: "Tiendas físicas",
    primary_key: ["id"],
    columns: [
      { name: "id", type: "integer", role: "id" },
      { name: "nombre", type: "varchar(80)", role: "dimension" },
    ],
  },
];
const relationships = [{ from: "facturas.sucursal_id", to: "sucursales.id" }];
const RELATION = "facturas.sucursal_id->sucursales.id";
const EDGE = "rel-0-facturas.sucursal_id-sucursales.id";
const STORAGE = "askyourdata.diagramLayout.prueba";

type Point = { x: number; y: number };

const stored = () => JSON.parse(window.localStorage.getItem(STORAGE) ?? "{}");
const store = (layout: object) => window.localStorage.setItem(STORAGE, JSON.stringify(layout));

async function open(props: Partial<SchemaFlowProps> = {}) {
  const view = render(
    <div style={{ width: 1200, height: 700 }}>
      <SchemaFlowDiagram
        tables={tables}
        relationships={relationships}
        storageKey="prueba"
        {...props}
      />
    </div>,
  );
  await screen.findByLabelText("Tiene descripción: total");
  return { ...view, host: document.querySelector<WarDiagram>("war-diagram")! };
}

/** Lo que avisa `war-diagram` cuando la persona hace algo sobre el lienzo. */
const emit = (host: WarDiagram, name: string, detail: object) =>
  act(() => void host.dispatchEvent(new CustomEvent(name, { detail })));
const clickTable = (host: WarDiagram, nodeId: string) => emit(host, "war-item-click", { nodeId });
const placeOf = (host: WarDiagram, id: string) => {
  const { x, y } = host.nodes.find((node) => node.id === id)!;
  return { x, y };
};
const clickButton = async (name: string) =>
  userEvent.click(await screen.findByRole("button", { name }));

afterEach(() => window.localStorage.clear());

describe("SchemaFlowDiagram", () => {
  it("guarda las opciones y el minimapa detrás de un botón, y abre el panel al elegir una tabla", async () => {
    const onAskTable = vi.fn();
    const { host } = await open({
      tables: [
        { ...tables[0]!, color: "blue" },
        { ...tables[1]!, color: "cyan" },
      ],
      onAskTable,
    });
    expect(host.nodes.map((node) => node.id)).toEqual(["facturas", "sucursales"]);
    expect(screen.getByRole("textbox", { name: "Buscar tabla o columna…" })).toBeInTheDocument();

    expect(host.showMinimap).toBe(false);
    await clickButton("Mostrar u ocultar minimapa");
    expect(host.showMinimap).toBe(true);
    await clickButton("Mostrar u ocultar minimapa");
    expect(host.showMinimap).toBe(false);

    expect(screen.queryByRole("button", { name: "Exportar imagen" })).not.toBeInTheDocument();
    await clickButton("Opciones del diagrama");
    for (const name of ["Flujo horizontal", "Cuadrícula", "Exportar imagen"])
      expect(screen.getByRole("button", { name })).toBeInTheDocument();

    expect(screen.getByLabelText("Agregar descripción a nombre")).toBeInTheDocument();
    await clickButton("Aplicar regla de contraste");
    expect(
      screen.queryByRole("button", { name: "Aplicar regla de contraste" }),
    ).not.toBeInTheDocument();

    clickTable(host, "facturas");
    expect(await screen.findByRole("complementary", { name: "facturas" })).toBeInTheDocument();
    await clickButton("Consultar sobre facturas");
    expect(onAskTable).toHaveBeenCalledWith("facturas");
  });

  it("suelta la tabla elegida con otro clic en ella o en el fondo", async () => {
    const onSelect = vi.fn();
    const { host } = await open({ onSelect });
    clickTable(host, "facturas");
    expect(onSelect).toHaveBeenLastCalledWith({ target_kind: "table", target_ref: "facturas" });
    clickTable(host, "facturas");
    expect(onSelect).toHaveBeenLastCalledWith(null);

    clickTable(host, "sucursales");
    expect(screen.getByRole("complementary", { name: "sucursales" })).toBeInTheDocument();
    emit(host, "war-selection-change", { current: [], source: "user" });
    expect(screen.queryByRole("complementary")).not.toBeInTheDocument();
  });

  it("permite comentar tabla y columna desde el panel y lo guarda para la IA", async () => {
    const onSaveTableAnnotations = vi.fn().mockResolvedValue(undefined);
    await open({ onSaveTableAnnotations });
    fireEvent.click(screen.getByLabelText("Agregar descripción a nombre"));

    const tableInput = await screen.findByLabelText("Descripción de la tabla (para la IA)");
    await userEvent.clear(tableInput);
    await userEvent.type(tableInput, "Catálogo oficial de sedes");
    await userEvent.type(
      screen.getByLabelText("Descripción de la columna: nombre"),
      "Nombre comercial visible en reportes",
    );
    await clickButton("Guardar descripciones");

    expect(onSaveTableAnnotations).toHaveBeenCalledWith({
      tableName: "sucursales",
      description: "Catálogo oficial de sedes",
      color: undefined,
      columnComments: { id: null, nombre: "Nombre comercial visible en reportes" },
    });
    expect(await screen.findByText("Guardado para la IA")).toBeInTheDocument();
    expect(await screen.findByLabelText("Tiene descripción: nombre")).toBeInTheDocument();
  });

  it("exporta el diagrama como imagen PNG desde el menú de opciones", async () => {
    // jsdom no dibuja: cualquier método del lienzo responde sin hacer nada.
    const canvas = new Proxy({} as Record<string, unknown>, {
      get: (known, name: string) =>
        known[name] ?? (() => ({ width: 80, addColorStop: () => undefined })),
    }) as unknown as CanvasRenderingContext2D;
    vi.stubGlobal("Path2D", class {});
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:esquema");
    vi.spyOn(URL, "revokeObjectURL").mockReturnValue(undefined);
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(canvas);
    const toBlob = vi
      .spyOn(HTMLCanvasElement.prototype, "toBlob")
      .mockImplementation((done) => done(new Blob(["png"], { type: "image/png" })));
    try {
      await open();
      await clickButton("Opciones del diagrama");
      await clickButton("Exportar imagen");
      expect(await screen.findByText("Imagen descargada")).toBeInTheDocument();
      expect(toBlob).toHaveBeenCalledTimes(1);
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
    }
  });

  it("recuerda dónde quedó cada tabla y lo olvida al restablecer el diseño", async () => {
    store({ layoutMode: "grid", positions: { facturas: { x: 520, y: 260 }, sucursales: { x: 880, y: 140 } } });
    const first = await open();
    expect(placeOf(first.host, "facturas")).toEqual({ x: 520, y: 260 });
    emit(first.host, "war-node-move", { id: "facturas", node: { x: 40.4, y: 300.6 } });
    expect(stored().positions).toEqual({ facturas: { x: 40, y: 301 }, sucursales: { x: 880, y: 140 } });

    first.unmount();
    const { host } = await open();
    expect(placeOf(host, "facturas")).toEqual({ x: 40, y: 301 });
    expect(placeOf(host, "sucursales")).toEqual({ x: 880, y: 140 });

    await clickButton("Opciones del diagrama");
    await clickButton("Restablecer diseño");
    expect(stored().positions).toEqual({});
    expect(placeOf(host, "facturas")).not.toEqual({ x: 40, y: 301 });
  });

  it.each([
    ["a la derecha", { x: 700, y: 0 }, (s: Point, t: Point) => s.x < t.x],
    ["a la izquierda", { x: -700, y: 0 }, (s: Point, t: Point) => s.x > t.x],
    ["debajo", { x: 0, y: 600 }, (s: Point, t: Point) => s.y < t.y],
    ["encima", { x: 0, y: -600 }, (s: Point, t: Point) => s.y > t.y],
  ])("con la otra tabla %s, la línea sale y llega por los lados que se miran", async (_, at, faces) => {
    store({ positions: { facturas: { x: 0, y: 0 }, sucursales: at } });
    const { host } = await open();
    const { source, target } = host.getConnectorRoute(EDGE)!;
    expect(faces(source, target)).toBe(true);
    // Ni el origen ni el destino quedan escondidos detrás de su tabla.
    expect(Math.hypot(source.x - target.x, source.y - target.y)).toBeLessThan(560);
  });

  it("permite elegir el lado de salida y de entrada de una línea, y lo recuerda", async () => {
    const chooseEdge = async () => {
      const view = await open();
      clickTable(view.host, "facturas");
      await clickButton("facturas.sucursal_id → sucursales.id");
      return view;
    };
    const { unmount } = await chooseEdge();
    await clickButton("Salida: Abajo");
    await clickButton("Entrada: Arriba");
    expect(stored().edgeSides).toEqual({ [RELATION]: { sourceSide: "bottom", targetSide: "top" } });

    unmount();
    await chooseEdge();
    for (const name of ["Salida: Abajo", "Entrada: Arriba"])
      expect(screen.getByRole("button", { name })).toHaveAttribute("aria-pressed", "true");
  });

  it("guarda por dónde se arrastró una línea y la vuelve a centrar", async () => {
    // Así se guardaba antes: un solo punto por línea.
    store({ edgeWaypoints: { [RELATION]: { x: 480, y: 65 } } });
    const { host } = await open();
    expect(host.edges[0]!.points).toEqual([{ x: 480, y: 65 }]);

    const points = [{ x: 480, y: 65 }, { x: 600, y: 90 }];
    emit(host, "war-connector-route-change", { id: EDGE, points });
    expect(stored().edgeWaypoints).toEqual({ [RELATION]: points });
    expect(screen.getByText("Arrastra los extremos o la línea para moverla")).toBeInTheDocument();

    await clickButton("Centrar línea");
    expect(screen.queryByRole("button", { name: "Centrar línea" })).not.toBeInTheDocument();
    expect(stored().edgeWaypoints).toEqual({});
    expect(host.edges[0]!.points).toBeUndefined();
  });

  it("«Centrar línea» suelta los extremos arrastrados y conserva los lados elegidos", async () => {
    const sides = { sourceSide: "bottom", targetSide: "top" };
    store({ edgeSides: { [RELATION]: { ...sides, sourceRatio: 0.72, targetRatio: 0.35 } } });
    const { host } = await open();
    emit(host, "war-connector-click", { id: EDGE });
    await clickButton("Centrar línea");
    expect(stored().edgeSides).toEqual({ [RELATION]: sides });
  });
});
