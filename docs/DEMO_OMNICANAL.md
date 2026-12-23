# Demo «Comercio omnicanal»: esquema

Esquema SQLite de la demo ampliada ([ADR 0011](adr/0011-demo-ampliada-con-semilla.md)): **26 tablas** con llaves foráneas e índices, pesos colombianos (COP) en enteros y nombres en español. El DDL vive en [`backend/app/demo/omnicanal_esquema.py`](../backend/app/demo/omnicanal_esquema.py); el generador de datos con semilla vive en [`backend/app/demo/omnicanal_seed.py`](../backend/app/demo/omnicanal_seed.py).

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
    facturas ||--o{ envios : "se entrega con"
    transportadoras ||--o{ envios : lleva
    bodegas ||--o{ envios : despacha
    ciudades ||--o{ envios : "es destino de"
    proveedores ||--o{ ordenes_compra : recibe
    bodegas ||--o{ ordenes_compra : "se surte con"
    ordenes_compra ||--|{ orden_compra_detalle : contiene
    productos ||--o{ orden_compra_detalle : "se compra en"
    factura_detalle ||--o{ garantias : "se reclama en"
    facturas ||--o{ casos_soporte : origina
    facturas ||--o{ encuestas_satisfaccion : "se califica en"
    sucursales ||--o{ gastos_sucursal : gasta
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
| `ordenes_compra`, `orden_compra_detalle` | Pedidos a proveedores, con fecha prometida y de recibo |
| `transportadoras`, `envios` | Entrega de las ventas en línea y mayoristas |
| `garantias` | Reclamos por línea de factura |
| `casos_soporte`, `encuestas_satisfaccion` | Atención después de la compra y nota del cliente |
| `gastos_sucursal` | Gastos mensuales de cada sucursal, sin salarios |

Todas las llaves foráneas tienen índice (lo comprueba `backend/tests/demo/test_omnicanal_esquema.py`).

## Generador con semilla

```bash
cd backend
uv run python -m app.demo.seed --dataset omnicanal --out demo/omnicanal.db --seed 42 --hasta 2026-12-01
```

- **Reproducible:** el mismo `--seed` (por defecto 42) y `--hasta` (por defecto, hoy) producen el mismo archivo byte a byte; sin red.
- **Ventana:** 730 días que terminan en `--hasta`. Sin `--dataset` (o con `--dataset ventas`) se genera «Ventas», sin cambios.
- **Datos ficticios:** correos `clienteNNNNN@example.com`, COP enteros, textos en español.
- **Plausibilidad:** más ventas en fines de semana y en junio, noviembre y diciembre; promociones (Día sin IVA, Black Friday, Navidad…) que aplican descuento; devoluciones (más en línea); pagos que suman el total de cada factura pagada; inventario igual a entradas + devoluciones − salidas y nunca negativo; metas mensuales cercanas a lo vendido. Las empresas compran sobre todo por mayorista y también en tienda y en línea.
- **Relaciones para descubrir:** unas transportadoras y unos proveedores incumplen más que otros, un envío tarde baja la calificación y abre más casos de soporte, y las garantías se concentran en algunos proveedores.
- **Las compras no cuadran con el inventario:** `movimientos_inventario` resume las entradas en pocas filas y no sale de `ordenes_compra`.
- **Al actualizar la aplicación:** si la base ya generada es de una versión con otras tablas y se vuelve a cargar la demo, se genera de nuevo. Una demo ya cargada sigue igual hasta que se elimine su fuente y se cargue otra vez.

| Tabla | Filas (semilla 42) | Tabla | Filas (semilla 42) |
|---|---|---|---|
| `facturas` | 20 000 | `factura_detalle` | ~42 000 |
| `pagos` | ~21 000 | `devoluciones` | ~2 100 |
| `movimientos_inventario` | ~32 000 | `inventario` | ~4 100 |
| `clientes` | 3 000 | `productos` | 216 |
| `categorias` | 57 (4 niveles) | `empleados` | 106 (4 niveles) |
| `envios` | ~7 200 | `encuestas_satisfaccion` | ~4 400 |
| `orden_compra_detalle` | ~3 100 | `ordenes_compra` | ~1 000 |
| `gastos_sucursal` | ~2 200 | `casos_soporte` | ~1 600 |
| `garantias` | ~900 | `transportadoras` | 5 |
| Resto (geografía, bodegas, proveedores, medios de pago, promociones, metas) | < 500 | | |

**Costo medido** (SQLite en un portátil, `--hasta 2026-12-01`): unos 0,9 s de generación y ~10 MB de archivo.

## Modelo semántico

[`examples/omnicanal/semantic-model.yaml`](../examples/omnicanal/semantic-model.yaml) describe las 26 tablas y la vista `catalogo` (dialecto `sqlite`): descripciones y sinónimos en español, roles de columna (`id`, `dimension`, `measure`, `time`), valores de muestra, las 38 relaciones (una por llave foránea y la de la vista), 24 métricas (ventas netas, valor vendido por producto, margen bruto y porcentual, ticket promedio, unidades, devoluciones, recaudo, salidas/entradas de inventario, meta de ventas, envíos y entregas a tiempo, compras a proveedores, garantías, casos de soporte, calificación y gastos) y tres roles: `gerencia_general`, `gerente_sucursal` (filtros por `{user.sucursales}`; las tablas que dependen de una factura llevan una copia de `facturas.sucursal_id` porque el guardián no admite subconsultas en el filtro) y `analista_logistica` (tablas ocultas). `clientes.documento` y `clientes.email` están ocultas.

- Las jerarquías de más de 3 niveles se describen en `business_context`; el esquema del modelo no tiene un campo de jerarquías. El motor une cada tabla una sola vez, así que no puede subir por `categorias.padre_id`: la vista `catalogo` da los 4 niveles en columnas y las métricas de producto e inventario se desglosan por ellas.
- Los valores de muestra **no** se repiten en descripciones ni sinónimos: solo salen con privacidad `samples`.
- `backend/tests/semantic/test_omnicanal_modelo.py` valida el YAML contra el esquema real generado por la semilla (tablas, columnas, tipos, llaves primarias y foráneas ↔ relaciones, valores de muestra existentes).
