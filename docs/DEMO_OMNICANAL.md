# Demo «Comercio omnicanal»: esquema

Esquema SQLite de la demo ampliada ([ADR 0011](adr/0011-demo-ampliada-con-semilla.md)): **18 tablas** con llaves foráneas e índices, pesos colombianos (COP) en enteros y nombres en español. El DDL vive en [`backend/app/demo/omnicanal_esquema.py`](../backend/app/demo/omnicanal_esquema.py); el generador de datos con semilla vive en [`backend/app/demo/omnicanal_seed.py`](../backend/app/demo/omnicanal_seed.py).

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

## Generador con semilla

```bash
cd backend
uv run python -m app.demo.seed --dataset omnicanal --out demo/omnicanal.db --seed 42 --hasta 2026-12-01
```

- **Reproducible:** el mismo `--seed` (por defecto 42) y `--hasta` (por defecto, hoy) producen el mismo archivo byte a byte; sin red.
- **Ventana:** 730 días que terminan en `--hasta`. Sin `--dataset` (o con `--dataset ventas`) se genera «Ventas», sin cambios.
- **Datos ficticios:** correos `clienteNNNNN@example.com`, COP enteros, textos en español.
- **Plausibilidad:** más ventas en fines de semana y en junio, noviembre y diciembre; promociones (Día sin IVA, Black Friday, Navidad…) que aplican descuento; devoluciones (más en línea); pagos que suman el total de cada factura pagada; inventario igual a entradas + devoluciones − salidas y nunca negativo; metas mensuales cercanas a lo vendido.

| Tabla | Filas (semilla 42) | Tabla | Filas (semilla 42) |
|---|---|---|---|
| `facturas` | 20 000 | `factura_detalle` | ~42 000 |
| `pagos` | ~21 000 | `devoluciones` | ~2 100 |
| `movimientos_inventario` | ~32 000 | `inventario` | ~4 100 |
| `clientes` | 3 000 | `productos` | 216 |
| `categorias` | 57 (4 niveles) | `empleados` | 106 (4 niveles) |
| Resto (geografía, bodegas, proveedores, medios de pago, promociones, metas) | < 500 | | |

**Costo medido** (SQLite en un portátil, `--hasta 2026-12-01`): unos 0,6 s de generación y ~9 MB de archivo.

## Modelo semántico

[`examples/omnicanal/semantic-model.yaml`](../examples/omnicanal/semantic-model.yaml) describe las 18 tablas y la vista `catalogo` (dialecto `sqlite`): descripciones y sinónimos en español, roles de columna (`id`, `dimension`, `measure`, `time`), valores de muestra, las 26 relaciones (una por llave foránea y la de la vista), 16 métricas (ventas netas, valor vendido por producto, margen bruto y porcentual, ticket promedio, unidades, devoluciones, recaudo, salidas/entradas de inventario, meta de ventas) y tres roles: `gerencia_general`, `gerente_sucursal` (filtros por `{user.sucursales}`; `factura_detalle`, `pagos` y `devoluciones` llevan una copia de `facturas.sucursal_id` porque el guardián no admite subconsultas en el filtro) y `analista_logistica` (tablas ocultas). `clientes.documento` y `clientes.email` están ocultas.

- Las jerarquías de más de 3 niveles se describen en `business_context`; el esquema del modelo no tiene un campo de jerarquías. El motor une cada tabla una sola vez, así que no puede subir por `categorias.padre_id`: la vista `catalogo` da los 4 niveles en columnas y las métricas de producto e inventario se desglosan por ellas.
- Los valores de muestra **no** se repiten en descripciones ni sinónimos: solo salen con privacidad `samples`.
- `backend/tests/semantic/test_omnicanal_modelo.py` valida el YAML contra el esquema real generado por la semilla (tablas, columnas, tipos, llaves primarias y foráneas ↔ relaciones, valores de muestra existentes).
