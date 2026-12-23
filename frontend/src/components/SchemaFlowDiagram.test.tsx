import { Position } from "@xyflow/react";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  applyEdgeEndpointSlotOffset,
  buildCustomWaypointEdgePath,
  projectPointToNodePerimeter,
  resolveAutoEdgeSides,
  resolveClearEdgeLabelPosition,
  resolvePerimeterAnchorPoint,
} from "@/lib/diagramExport";
import {
  findTableColorConflicts,
  hueDistance,
  resolveTableThemeMap,
} from "@/lib/schemaColors";
import { SchemaFlowDiagram } from "./SchemaFlowDiagram";

const sampleTables = [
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

const sampleRelationships = [{ from: "facturas.sucursal_id", to: "sucursales.id" }];

describe("schemaColors contrast rule", () => {
  it("asigna colores con separación >= 45° a tablas conectadas y detecta tonos parecidos", () => {
    const autoMap = resolveTableThemeMap(
      [
        { name: "facturas" },
        { name: "factura_detalle" },
        { name: "sucursales" },
        { name: "productos" },
        { name: "clientes" },
        { name: "ventas_diarias" },
        { name: "ventas_mensuales" },
      ],
      [
        { from: "facturas.cliente_id", to: "clientes.id" },
        { from: "facturas.sucursal_id", to: "sucursales.id" },
        { from: "factura_detalle.factura_id", to: "facturas.id" },
        { from: "factura_detalle.producto_id", to: "productos.id" },
        { from: "ventas_diarias.sucursal_id", to: "sucursales.id" },
        { from: "ventas_mensuales.sucursal_id", to: "sucursales.id" },
      ],
    );

    const facturasHue = autoMap.get("facturas")!.hue;
    const clientesHue = autoMap.get("clientes")!.hue;
    expect(hueDistance(facturasHue, clientesHue)).toBeGreaterThanOrEqual(45);

    const similarMap = resolveTableThemeMap(
      [
        { name: "facturas", color: "blue" },
        { name: "clientes", color: "cyan" },
      ],
      [{ from: "facturas.cliente_id", to: "clientes.id" }],
    );
    const conflicts = findTableColorConflicts(
      [
        { name: "facturas", color: "blue" },
        { name: "clientes", color: "cyan" },
      ],
      [{ from: "facturas.cliente_id", to: "clientes.id" }],
      similarMap,
    );
    expect(conflicts).toHaveLength(1);
    expect(conflicts[0]?.reason).toBe("similar");
  });
});

describe("SchemaFlowDiagram", () => {
  it("oculta por defecto las opciones del diagrama, muestra iconos de comentario y abre panel lateral al hacer clic en tabla", async () => {
    const onAskTable = vi.fn();
    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={[
            { ...sampleTables[0]!, color: "blue" },
            { ...sampleTables[1]!, color: "cyan" },
          ]}
          relationships={sampleRelationships}
          onAskTable={onAskTable}
        />
      </div>,
    );

    const facturasNode = await screen.findByTestId("rf__node-facturas");
    expect(facturasNode).toBeInTheDocument();
    expect(screen.getByTestId("rf__node-sucursales")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Buscar tabla o columna…" })).toBeInTheDocument();

    // Panel superior derecho y minimapa ocultos por defecto
    expect(screen.queryByRole("button", { name: "Flujo horizontal" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cuadrícula" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Exportar imagen" })).not.toBeInTheDocument();
    expect(document.querySelector(".react-flow__minimap")).not.toBeInTheDocument();

    // Al pulsar el icono del minimapa lo muestra y vuelve a ocultarlo al pulsar de nuevo
    const minimapToggle = screen.getByRole("button", { name: "Mostrar u ocultar minimapa" });
    await userEvent.click(minimapToggle);
    expect(document.querySelector(".react-flow__minimap")).toBeInTheDocument();
    await userEvent.click(minimapToggle);
    expect(document.querySelector(".react-flow__minimap")).not.toBeInTheDocument();

    // Al pulsar el icono de opciones muestra el menú completo
    await userEvent.click(screen.getByRole("button", { name: "Opciones del diagrama" }));
    expect(screen.getByRole("button", { name: "Flujo horizontal" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cuadrícula" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Exportar imagen" })).toBeInTheDocument();

    // Iconos de comentario por columna (con y sin comentario)
    expect(screen.getByLabelText("Tiene descripción: total")).toBeInTheDocument();
    expect(screen.getByLabelText("Agregar descripción a nombre")).toBeInTheDocument();

    const fixBtn = screen.getByRole("button", { name: "Aplicar regla de contraste" });
    await userEvent.click(fixBtn);
    expect(screen.queryByRole("button", { name: "Aplicar regla de contraste" })).not.toBeInTheDocument();

    fireEvent.click(facturasNode);
    const panel = await screen.findByRole("complementary", { name: "facturas" });
    expect(panel).toBeInTheDocument();

    const askBtn = await screen.findByRole("button", { name: "Consultar sobre facturas" });
    await userEvent.click(askBtn);
    expect(onAskTable).toHaveBeenCalledWith("facturas");
  });

  it("permite agregar comentarios a tabla y columna desde el panel lateral y los guarda para la IA", async () => {
    const onSaveTableAnnotations = vi.fn().mockResolvedValue(undefined);
    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          onSaveTableAnnotations={onSaveTableAnnotations}
        />
      </div>,
    );

    const addNombreCommentBtn = await screen.findByLabelText("Agregar descripción a nombre");
    fireEvent.click(addNombreCommentBtn);

    const tableInput = await screen.findByLabelText("Descripción de la tabla (para la IA)");
    const colInput = await screen.findByLabelText("Descripción de la columna: nombre");

    await userEvent.clear(tableInput);
    await userEvent.type(tableInput, "Catálogo oficial de sedes");
    await userEvent.type(colInput, "Nombre comercial visible en reportes");

    await userEvent.click(screen.getByRole("button", { name: "Guardar descripciones" }));

    expect(onSaveTableAnnotations).toHaveBeenCalledWith({
      tableName: "sucursales",
      description: "Catálogo oficial de sedes",
      color: undefined,
      columnComments: {
        id: null,
        nombre: "Nombre comercial visible en reportes",
      },
    });
    expect(await screen.findByText("Guardado para la IA")).toBeInTheDocument();
    expect(await screen.findByLabelText("Tiene descripción: nombre")).toBeInTheDocument();
  });

  it("exporta el diagrama como imagen PNG desde el menú de opciones", async () => {
    const createObjectUrlSpy = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:esquema");
    const revokeObjectUrlSpy = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => undefined);
    const fakeCtx = {
      scale: vi.fn(),
      fillRect: vi.fn(),
      beginPath: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      translate: vi.fn(),
      rotate: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      quadraticCurveTo: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(),
      clip: vi.fn(),
      measureText: vi.fn(() => ({ width: 80 })),
      fillText: vi.fn(),
      setLineDash: vi.fn(),
      createLinearGradient: vi.fn(() => ({ addColorStop: vi.fn() })),
    } as unknown as CanvasRenderingContext2D;
    const getContextSpy = vi
      .spyOn(HTMLCanvasElement.prototype, "getContext")
      .mockReturnValue(fakeCtx);
    const toBlobSpy = vi
      .spyOn(HTMLCanvasElement.prototype, "toBlob")
      .mockImplementation((cb) => cb(new Blob(["png"], { type: "image/png" })));

    try {
      render(
        <div style={{ width: 1200, height: 700 }}>
          <SchemaFlowDiagram tables={sampleTables} relationships={sampleRelationships} />
        </div>,
      );

      await screen.findByTestId("rf__node-facturas");
      await userEvent.click(screen.getByRole("button", { name: "Opciones del diagrama" }));
      await userEvent.click(screen.getByRole("button", { name: "Exportar imagen" }));

      expect(toBlobSpy).toHaveBeenCalledTimes(1);
      expect(await screen.findByText("Imagen descargada")).toBeInTheDocument();
    } finally {
      createObjectUrlSpy.mockRestore();
      revokeObjectUrlSpy.mockRestore();
      getContextSpy.mockRestore();
      toBlobSpy.mockRestore();
    }
  });

  it("restaura posiciones guardadas en localStorage y las limpia al restablecer el diseño", async () => {
    window.localStorage.setItem(
      "askyourdata.diagramLayout.ventas-demo",
      JSON.stringify({
        layoutMode: "grid",
        positions: {
          facturas: { x: 520, y: 260 },
          sucursales: { x: 880, y: 140 },
        },
      }),
    );

    const { unmount } = render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-demo"
        />
      </div>,
    );

    const facturasNode = await screen.findByTestId("rf__node-facturas");
    expect(facturasNode.style.transform).toContain("translate(520px, 260px)");
    expect(screen.getByTestId("rf__node-sucursales").style.transform).toContain(
      "translate(880px, 140px)",
    );

    // Al salir y volver a entrar debe conservar las mismas posiciones
    unmount();
    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-demo"
        />
      </div>,
    );
    const reloadedFacturas = await screen.findByTestId("rf__node-facturas");
    expect(reloadedFacturas.style.transform).toContain("translate(520px, 260px)");

    // Al desplegar opciones y pulsar "Restablecer diseño" limpia las posiciones personalizadas
    await userEvent.click(screen.getByRole("button", { name: "Opciones del diagrama" }));
    await userEvent.click(screen.getByRole("button", { name: "Restablecer diseño" }));
    const savedAfterReset = JSON.parse(
      window.localStorage.getItem("askyourdata.diagramLayout.ventas-demo") ?? "{}",
    ) as { positions?: Record<string, unknown> };
    expect(savedAfterReset.positions).toEqual({});
    expect(screen.getByTestId("rf__node-facturas").style.transform).not.toContain(
      "translate(520px, 260px)",
    );
  });

  it("acomoda automáticamente el lado de salida y entrada (arriba, abajo, izquierda, derecha) según dónde se mueva la tabla", () => {
    expect(
      resolveAutoEdgeSides({ x: 40, y: 100 }, 200, { x: 460, y: 100 }, 200, false),
    ).toEqual({ sourceSide: "right", targetSide: "left" });

    // Cuando la tabla destino se mueve a la izquierda de la tabla origen
    expect(
      resolveAutoEdgeSides({ x: 460, y: 100 }, 200, { x: 40, y: 100 }, 200, false),
    ).toEqual({ sourceSide: "left", targetSide: "right" });

    // Cuando la tabla destino se mueve debajo de la tabla origen
    expect(
      resolveAutoEdgeSides({ x: 100, y: 40 }, 200, { x: 120, y: 360 }, 200, false),
    ).toEqual({ sourceSide: "bottom", targetSide: "top" });

    // Cuando la tabla destino se mueve encima de la tabla origen
    expect(
      resolveAutoEdgeSides({ x: 100, y: 360 }, 200, { x: 120, y: 40 }, 200, false),
    ).toEqual({ sourceSide: "top", targetSide: "bottom" });
  });

  it("desplaza la etiqueta de la relación fuera de las tablas cuando el punto medio cae encima de una tabla", () => {
    const obstacle = { id: "productos", x: 350, y: 120, width: 288, height: 220 };
    const pos = resolveClearEdgeLabelPosition({
      edgePath: "M 200 100 L 494 100 L 494 230 L 494 420 L 760 420",
      defaultX: 494,
      defaultY: 230,
      sourceX: 200,
      sourceY: 100,
      targetX: 760,
      targetY: 420,
      labelText: "sucursal_id → id",
      obstacles: [obstacle],
    });

    const overlapsObstacle =
      pos.x > obstacle.x - 60 &&
      pos.x < obstacle.x + obstacle.width + 60 &&
      pos.y > obstacle.y - 16 &&
      pos.y < obstacle.y + obstacle.height + 16;
    expect(overlapsObstacle).toBe(false);
  });

  it("permite elegir el lado de salida y entrada (arriba, abajo, izquierda, derecha) de una línea y lo guarda en localStorage", async () => {
    window.localStorage.removeItem("askyourdata.diagramLayout.ventas-lados");

    const { unmount } = render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-lados"
        />
      </div>,
    );

    const facturasNode = await screen.findByTestId("rf__node-facturas");
    fireEvent.click(facturasNode);

    const relationBtn = await screen.findByRole("button", {
      name: "facturas.sucursal_id → sucursales.id",
    });
    await userEvent.click(relationBtn);

    const exitBottomBtn = await screen.findByRole("button", { name: "Salida: Abajo" });
    const entryTopBtn = screen.getByRole("button", { name: "Entrada: Arriba" });
    await userEvent.click(exitBottomBtn);
    await userEvent.click(entryTopBtn);

    const stored = JSON.parse(
      window.localStorage.getItem("askyourdata.diagramLayout.ventas-lados") ?? "{}",
    ) as { edgeSides?: Record<string, { sourceSide?: string; targetSide?: string }> };
    expect(stored.edgeSides?.["facturas.sucursal_id->sucursales.id"]).toEqual({
      sourceSide: "bottom",
      targetSide: "top",
    });

    // Al volver a entrar conserva los lados elegidos
    unmount();
    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-lados"
        />
      </div>,
    );

    fireEvent.click(await screen.findByTestId("rf__node-facturas"));
    await userEvent.click(
      await screen.findByRole("button", {
        name: "facturas.sucursal_id → sucursales.id",
      }),
    );
    expect(screen.getByRole("button", { name: "Salida: Abajo" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByRole("button", { name: "Entrada: Arriba" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
  });

  it("calcula rutas personalizadas por el punto arrastrado y permite centrar o restaurar la línea", async () => {
    const [zPath, zx, zy] = buildCustomWaypointEdgePath({
      sourceX: 200,
      sourceY: 120,
      sourcePosition: Position.Right,
      targetX: 600,
      targetY: 280,
      targetPosition: Position.Left,
      waypoint: { x: 420, y: 200 },
    });
    expect(zPath).toContain("M 200 120");
    expect(zPath).toContain("420");
    expect(zPath).toContain("600 280");
    expect({ zx, zy }).toEqual({ zx: 420, zy: 200 });

    // Puente en U por encima de las tablas para esquivar obstáculos
    const [uPath, ux, uy] = buildCustomWaypointEdgePath({
      sourceX: 200,
      sourceY: 220,
      sourcePosition: Position.Right,
      targetX: 600,
      targetY: 240,
      targetPosition: Position.Left,
      waypoint: { x: 390, y: 40 },
    });
    expect(uPath).toContain("40");
    expect({ ux, uy }).toEqual({ ux: 390, uy: 40 });

    window.localStorage.setItem(
      "askyourdata.diagramLayout.ventas-ruta",
      JSON.stringify({
        layoutMode: "flow",
        edgeWaypoints: {
          "facturas.sucursal_id->sucursales.id": { x: 480, y: 65 },
        },
      }),
    );

    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-ruta"
        />
      </div>,
    );

    fireEvent.click(await screen.findByTestId("rf__node-facturas"));
    await userEvent.click(
      await screen.findByRole("button", {
        name: "facturas.sucursal_id → sucursales.id",
      }),
    );

    expect(screen.getByText("Arrastra los extremos o la línea para moverla")).toBeInTheDocument();
    const resetEdgeBtn = screen.getByRole("button", { name: "Centrar línea" });
    await userEvent.click(resetEdgeBtn);

    expect(screen.queryByRole("button", { name: "Centrar línea" })).not.toBeInTheDocument();
    const storedAfter = JSON.parse(
      window.localStorage.getItem("askyourdata.diagramLayout.ventas-ruta") ?? "{}",
    ) as { edgeWaypoints?: Record<string, unknown> };
    expect(storedAfter.edgeWaypoints?.["facturas.sucursal_id->sucursales.id"]).toBeUndefined();
  });

  it("proyecta la salida o entrada de una línea en cualquier borde de la tabla y separa puertos compartidos", async () => {
    const rect = { id: "sucursales", x: 100, y: 100, width: 288, height: 200 };

    // Arrastrar hacia arriba proyecta sobre el borde superior
    const topProj = projectPointToNodePerimeter({ x: 244, y: 92 }, rect);
    expect(topProj.side).toBe("top");
    expect(topProj.ratio).toBeCloseTo(0.5, 2);
    expect(resolvePerimeterAnchorPoint(rect, topProj.side, topProj.ratio)).toEqual({
      x: 244,
      y: 100,
      position: Position.Top,
    });

    // Arrastrar hacia el borde derecho inferior cambia de altura sobre el mismo lado
    const rightLowProj = projectPointToNodePerimeter({ x: 396, y: 260 }, rect);
    expect(rightLowProj.side).toBe("right");
    expect(rightLowProj.ratio).toBeCloseTo(0.8, 2);
    expect(resolvePerimeterAnchorPoint(rect, rightLowProj.side, rightLowProj.ratio)).toEqual({
      x: 388,
      y: 260,
      position: Position.Right,
    });

    // Dos líneas en el mismo puerto se desplazan en direcciones opuestas dentro de la tabla
    const p1 = applyEdgeEndpointSlotOffset({ x: 388, y: 160 }, Position.Right, rect, -7);
    const p2 = applyEdgeEndpointSlotOffset({ x: 388, y: 160 }, Position.Right, rect, 7);
    expect(p1.y).toBe(153);
    expect(p2.y).toBe(167);
    expect(p2.y - p1.y).toBe(14);

    // Ratios guardados en localStorage también habilitan "Centrar línea" y se limpian al pulsarla
    window.localStorage.setItem(
      "askyourdata.diagramLayout.ventas-extremos",
      JSON.stringify({
        layoutMode: "flow",
        edgeSides: {
          "facturas.sucursal_id->sucursales.id": {
            sourceSide: "bottom",
            sourceRatio: 0.72,
            targetSide: "top",
            targetRatio: 0.35,
          },
        },
      }),
    );

    render(
      <div style={{ width: 1200, height: 700 }}>
        <SchemaFlowDiagram
          tables={sampleTables}
          relationships={sampleRelationships}
          storageKey="ventas-extremos"
        />
      </div>,
    );

    fireEvent.click(await screen.findByTestId("rf__node-facturas"));
    await userEvent.click(
      await screen.findByRole("button", {
        name: "facturas.sucursal_id → sucursales.id",
      }),
    );

    await userEvent.click(screen.getByRole("button", { name: "Centrar línea" }));
    const storedAfter = JSON.parse(
      window.localStorage.getItem("askyourdata.diagramLayout.ventas-extremos") ?? "{}",
    ) as {
      edgeSides?: Record<
        string,
        { sourceSide?: string; targetSide?: string; sourceRatio?: number; targetRatio?: number }
      >;
    };
    expect(storedAfter.edgeSides?.["facturas.sucursal_id->sucursales.id"]).toEqual({
      sourceSide: "bottom",
      targetSide: "top",
    });
  });
});
