import { describe, expect, it } from "vitest";
import { findTableColorConflicts, hueDistance, resolveTableThemeMap } from "./schemaColors";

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
