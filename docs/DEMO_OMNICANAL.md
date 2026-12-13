# Demo «Comercio omnicanal»: esquema

Esquema SQLite de la demo ampliada ([ADR 0011](adr/0011-demo-ampliada-con-semilla.md)): **18 tablas** con llaves foráneas e índices, pesos colombianos (COP) en enteros y nombres en español. El DDL vive en [`backend/app/demo/omnicanal_esquema.py`](../backend/app/demo/omnicanal_esquema.py); el generador de datos con semilla se agrega en otra tarea de la épica #261.

Es un dataset **aparte** de «Ventas» (`app.demo.seed`, 7 tablas): vive en otro archivo SQLite y «Ventas» no se modifica, así que sigue funcionando igual.

## Jerarquías

| Jerarquía | Niveles |
|---|---|
| Venta | `regiones` → `ciudades` → `sucursales` → `facturas` → `factura_detalle` → `productos` → `categorias` → `categorias` (padre): 7 saltos |
| Catálogo | `categorias.padre_id` (autorreferencia), hasta 4 niveles |
| Organización | `empleados.jefe_id` (autorreferencia) |
| Logística | `ciudades` → `sucursales` → `bodegas` → `inventario` / `movimientos_inventario` |

## Diagrama ER

```mermaid
erDiagram
    regiones ||--o{ ciudades : tiene
    ciudades ||--o{ sucursales : tiene
    ciudades ||--o{ bodegas : ubica
    ciudades ||--o{ proveedores : ubica
    ciudades ||--o{ clientes : ubica
    sucursales ||--o{ bodegas : opera
    sucursales ||--o{ empleados : emplea
    sucursales ||--o{ facturas : vende
    sucursales ||--o{ metas_ventas : "tiene meta"
    empleados ||--o{ empleados : "es jefe de"
    empleados ||--o{ facturas : atiende
    clientes ||--o{ facturas : compra
    promociones ||--o{ facturas : aplica
    facturas ||--|{ factura_detalle : contiene
    facturas ||--o{ pagos : "se paga con"
    medios_pago ||--o{ pagos : clasifica
    factura_detalle ||--o{ devoluciones : "se devuelve"
    productos ||--o{ factura_detalle : "se vende en"
    categorias ||--o{ categorias : "es padre de"
    categorias ||--o{ productos : agrupa
    proveedores ||--o{ productos : surte
    bodegas ||--o{ inventario : guarda
    productos ||--o{ inventario : "existe en"
    bodegas ||--o{ movimientos_inventario : registra
    productos ||--o{ movimientos_inventario : mueve
```

## Tablas

| Tabla | Contenido |
|---|---|
| `regiones`, `ciudades`, `sucursales` | Geografía y puntos de venta (`tipo`: tienda, outlet, virtual) |
| `bodegas`, `inventario`, `movimientos_inventario` | Existencias por bodega y su historial |
| `categorias`, `productos`, `proveedores` | Catálogo jerárquico y quién lo surte |
| `clientes`, `empleados` | Compradores y personal (con jefe) |
| `facturas`, `factura_detalle` | Ventas por canal (`TIENDA`, `ONLINE`, `MAYORISTA`) |
| `pagos`, `medios_pago` | Cómo se pagó cada factura (puede ser en varios pagos) |
| `devoluciones` | Devoluciones por línea de factura |
| `promociones`, `metas_ventas` | Campañas con descuento y meta mensual por sucursal |

Todas las llaves foráneas tienen índice (lo comprueba `backend/tests/demo/test_omnicanal_esquema.py`).
