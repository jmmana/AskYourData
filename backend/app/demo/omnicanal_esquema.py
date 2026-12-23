"""Esquema SQLite de la demo «Comercio omnicanal» (26 tablas, ADR 0011).

Solo define el DDL: el generador de datos con semilla lo llena en otra tarea. Es un dataset
aparte de «Ventas» (`app.demo.seed`), que no se modifica: viven en archivos SQLite distintos.
Los montos son pesos colombianos (COP) enteros.

Jerarquías de más de 3 niveles:

- Geografía: regiones → ciudades → sucursales → facturas → factura_detalle → productos →
  categorias → categorias (padre): 7 saltos de llave foránea.
- Catálogo: categorias se autorreferencia (`padre_id`) hasta 4 niveles; la vista `catalogo` los
  da en columnas.
- Organización: empleados se autorreferencia (`jefe_id`).
"""

from __future__ import annotations

import sqlite3

DDL = """
CREATE TABLE regiones (
    id      INTEGER PRIMARY KEY,
    nombre  VARCHAR(40) NOT NULL UNIQUE
);

CREATE TABLE ciudades (
    id         INTEGER PRIMARY KEY,
    region_id  INTEGER     NOT NULL REFERENCES regiones (id),
    nombre     VARCHAR(60) NOT NULL,
    UNIQUE (region_id, nombre)
);

CREATE TABLE sucursales (
    id             INTEGER PRIMARY KEY,
    ciudad_id      INTEGER     NOT NULL REFERENCES ciudades (id),
    nombre         VARCHAR(80) NOT NULL,
    tipo           VARCHAR(12) NOT NULL,
    abierta_desde  DATE        NOT NULL
);

CREATE TABLE bodegas (
    id           INTEGER PRIMARY KEY,
    sucursal_id  INTEGER REFERENCES sucursales (id),
    ciudad_id    INTEGER     NOT NULL REFERENCES ciudades (id),
    nombre       VARCHAR(80) NOT NULL,
    tipo         VARCHAR(12) NOT NULL
);

CREATE TABLE categorias (
    id        INTEGER PRIMARY KEY,
    padre_id  INTEGER REFERENCES categorias (id),
    nombre    VARCHAR(60) NOT NULL,
    nivel     INTEGER     NOT NULL
);

-- Los 4 niveles del catálogo en columnas, para agrupar sin subir por `padre_id`.
CREATE VIEW catalogo AS
SELECT
    linea.id          AS categoria_id,
    principal.nombre  AS categoria_principal,
    sub.nombre        AS subcategoria,
    grupo.nombre      AS grupo,
    linea.nombre      AS linea
FROM categorias AS linea
JOIN categorias AS grupo ON grupo.id = linea.padre_id
JOIN categorias AS sub ON sub.id = grupo.padre_id
JOIN categorias AS principal ON principal.id = sub.padre_id
WHERE linea.nivel = 4;

CREATE TABLE proveedores (
    id         INTEGER PRIMARY KEY,
    ciudad_id  INTEGER      NOT NULL REFERENCES ciudades (id),
    nombre     VARCHAR(120) NOT NULL,
    nit        VARCHAR(20)  NOT NULL UNIQUE
);

CREATE TABLE productos (
    id            INTEGER PRIMARY KEY,
    categoria_id  INTEGER      NOT NULL REFERENCES categorias (id),
    proveedor_id  INTEGER      NOT NULL REFERENCES proveedores (id),
    sku           VARCHAR(20)  NOT NULL UNIQUE,
    nombre        VARCHAR(120) NOT NULL,
    marca         VARCHAR(40)  NOT NULL,
    precio_lista  INTEGER      NOT NULL,
    costo         INTEGER      NOT NULL
);

CREATE TABLE clientes (
    id         INTEGER PRIMARY KEY,
    ciudad_id  INTEGER      NOT NULL REFERENCES ciudades (id),
    nombre     VARCHAR(120) NOT NULL,
    documento  VARCHAR(20)  NOT NULL,
    email      VARCHAR(160),
    segmento   VARCHAR(20)  NOT NULL,
    creado_en  DATE         NOT NULL
);

CREATE TABLE empleados (
    id             INTEGER PRIMARY KEY,
    sucursal_id    INTEGER      NOT NULL REFERENCES sucursales (id),
    jefe_id        INTEGER REFERENCES empleados (id),
    nombre         VARCHAR(120) NOT NULL,
    cargo          VARCHAR(40)  NOT NULL,
    fecha_ingreso  DATE         NOT NULL
);

CREATE TABLE medios_pago (
    id      INTEGER PRIMARY KEY,
    nombre  VARCHAR(40) NOT NULL UNIQUE,
    tipo    VARCHAR(20) NOT NULL
);

CREATE TABLE promociones (
    id            INTEGER PRIMARY KEY,
    nombre        VARCHAR(80) NOT NULL,
    tipo          VARCHAR(20) NOT NULL,
    porcentaje    INTEGER     NOT NULL,
    fecha_inicio  DATE        NOT NULL,
    fecha_fin     DATE        NOT NULL
);

CREATE TABLE facturas (
    id            INTEGER PRIMARY KEY,
    numero        VARCHAR(20) NOT NULL UNIQUE,
    fecha         DATE        NOT NULL,
    cliente_id    INTEGER     NOT NULL REFERENCES clientes (id),
    sucursal_id   INTEGER     NOT NULL REFERENCES sucursales (id),
    empleado_id   INTEGER REFERENCES empleados (id),
    promocion_id  INTEGER REFERENCES promociones (id),
    canal         VARCHAR(12) NOT NULL,
    subtotal      INTEGER     NOT NULL,
    descuento     INTEGER     NOT NULL DEFAULT 0,
    impuesto      INTEGER     NOT NULL,
    total         INTEGER     NOT NULL,
    estado        VARCHAR(12) NOT NULL
);

CREATE TABLE factura_detalle (
    id               INTEGER PRIMARY KEY,
    factura_id       INTEGER NOT NULL REFERENCES facturas (id),
    producto_id      INTEGER NOT NULL REFERENCES productos (id),
    cantidad         INTEGER NOT NULL,
    precio_unitario  INTEGER NOT NULL,
    total_linea      INTEGER NOT NULL,
    sucursal_id      INTEGER NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE pagos (
    id             INTEGER PRIMARY KEY,
    factura_id     INTEGER NOT NULL REFERENCES facturas (id),
    medio_pago_id  INTEGER NOT NULL REFERENCES medios_pago (id),
    fecha          DATE    NOT NULL,
    valor          INTEGER NOT NULL,
    sucursal_id    INTEGER NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE devoluciones (
    id                 INTEGER PRIMARY KEY,
    factura_detalle_id INTEGER     NOT NULL REFERENCES factura_detalle (id),
    fecha              DATE        NOT NULL,
    cantidad           INTEGER     NOT NULL,
    motivo             VARCHAR(40) NOT NULL,
    valor              INTEGER     NOT NULL,
    sucursal_id        INTEGER     NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE inventario (
    bodega_id    INTEGER NOT NULL REFERENCES bodegas (id),
    producto_id  INTEGER NOT NULL REFERENCES productos (id),
    existencias  INTEGER NOT NULL,
    minimo       INTEGER NOT NULL,
    PRIMARY KEY (bodega_id, producto_id)
);

CREATE TABLE movimientos_inventario (
    id           INTEGER PRIMARY KEY,
    bodega_id    INTEGER     NOT NULL REFERENCES bodegas (id),
    producto_id  INTEGER     NOT NULL REFERENCES productos (id),
    fecha        DATE        NOT NULL,
    tipo         VARCHAR(12) NOT NULL,
    cantidad     INTEGER     NOT NULL
);

CREATE TABLE metas_ventas (
    sucursal_id  INTEGER NOT NULL REFERENCES sucursales (id),
    mes          DATE    NOT NULL,
    meta         INTEGER NOT NULL,
    PRIMARY KEY (sucursal_id, mes)
);

CREATE TABLE transportadoras (
    id               INTEGER PRIMARY KEY,
    nombre           VARCHAR(60) NOT NULL UNIQUE,
    tipo             VARCHAR(12) NOT NULL,
    dias_prometidos  INTEGER     NOT NULL
);

CREATE TABLE envios (
    id                 INTEGER PRIMARY KEY,
    factura_id         INTEGER     NOT NULL REFERENCES facturas (id),
    transportadora_id  INTEGER     NOT NULL REFERENCES transportadoras (id),
    bodega_id          INTEGER     NOT NULL REFERENCES bodegas (id),
    ciudad_id          INTEGER     NOT NULL REFERENCES ciudades (id),
    fecha_despacho     DATE        NOT NULL,
    fecha_prometida    DATE        NOT NULL,
    fecha_entrega      DATE,
    estado             VARCHAR(12) NOT NULL,
    costo              INTEGER     NOT NULL,
    sucursal_id        INTEGER     NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE ordenes_compra (
    id               INTEGER PRIMARY KEY,
    numero           VARCHAR(20) NOT NULL UNIQUE,
    proveedor_id     INTEGER     NOT NULL REFERENCES proveedores (id),
    bodega_id        INTEGER     NOT NULL REFERENCES bodegas (id),
    fecha            DATE        NOT NULL,
    fecha_prometida  DATE        NOT NULL,
    fecha_recibo     DATE,
    estado           VARCHAR(12) NOT NULL,
    total            INTEGER     NOT NULL
);

CREATE TABLE orden_compra_detalle (
    id               INTEGER PRIMARY KEY,
    orden_compra_id  INTEGER NOT NULL REFERENCES ordenes_compra (id),
    producto_id      INTEGER NOT NULL REFERENCES productos (id),
    cantidad         INTEGER NOT NULL,
    costo_unitario   INTEGER NOT NULL,
    total_linea      INTEGER NOT NULL
);

CREATE TABLE garantias (
    id                  INTEGER PRIMARY KEY,
    factura_detalle_id  INTEGER     NOT NULL REFERENCES factura_detalle (id),
    fecha               DATE        NOT NULL,
    falla               VARCHAR(40) NOT NULL,
    estado              VARCHAR(12) NOT NULL,
    costo               INTEGER     NOT NULL,
    sucursal_id         INTEGER     NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE casos_soporte (
    id            INTEGER PRIMARY KEY,
    factura_id    INTEGER     NOT NULL REFERENCES facturas (id),
    fecha         DATE        NOT NULL,
    canal         VARCHAR(12) NOT NULL,
    motivo        VARCHAR(40) NOT NULL,
    prioridad     VARCHAR(8)  NOT NULL,
    estado        VARCHAR(12) NOT NULL,
    fecha_cierre  DATE,
    sucursal_id   INTEGER     NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE encuestas_satisfaccion (
    id            INTEGER PRIMARY KEY,
    factura_id    INTEGER NOT NULL REFERENCES facturas (id),
    fecha         DATE    NOT NULL,
    calificacion  INTEGER NOT NULL,
    recomienda    INTEGER NOT NULL,
    sucursal_id   INTEGER NOT NULL  -- copia de facturas.sucursal_id
);

CREATE TABLE gastos_sucursal (
    id           INTEGER PRIMARY KEY,
    sucursal_id  INTEGER     NOT NULL REFERENCES sucursales (id),
    mes          DATE        NOT NULL,
    tipo         VARCHAR(16) NOT NULL,
    valor        INTEGER     NOT NULL
);

CREATE INDEX ix_ciudades_region ON ciudades (region_id);
CREATE INDEX ix_sucursales_ciudad ON sucursales (ciudad_id);
CREATE INDEX ix_bodegas_sucursal ON bodegas (sucursal_id);
CREATE INDEX ix_bodegas_ciudad ON bodegas (ciudad_id);
CREATE INDEX ix_categorias_padre ON categorias (padre_id);
CREATE INDEX ix_proveedores_ciudad ON proveedores (ciudad_id);
CREATE INDEX ix_productos_categoria ON productos (categoria_id);
CREATE INDEX ix_productos_proveedor ON productos (proveedor_id);
CREATE INDEX ix_clientes_ciudad ON clientes (ciudad_id);
CREATE INDEX ix_empleados_sucursal ON empleados (sucursal_id);
CREATE INDEX ix_empleados_jefe ON empleados (jefe_id);
CREATE INDEX ix_facturas_fecha ON facturas (fecha);
CREATE INDEX ix_facturas_cliente ON facturas (cliente_id);
CREATE INDEX ix_facturas_sucursal ON facturas (sucursal_id);
CREATE INDEX ix_facturas_empleado ON facturas (empleado_id);
CREATE INDEX ix_facturas_promocion ON facturas (promocion_id);
CREATE INDEX ix_detalle_factura ON factura_detalle (factura_id);
CREATE INDEX ix_detalle_producto ON factura_detalle (producto_id);
CREATE INDEX ix_pagos_factura ON pagos (factura_id);
CREATE INDEX ix_pagos_medio ON pagos (medio_pago_id);
CREATE INDEX ix_devoluciones_detalle ON devoluciones (factura_detalle_id);
CREATE INDEX ix_inventario_producto ON inventario (producto_id);
CREATE INDEX ix_movimientos_bodega ON movimientos_inventario (bodega_id, fecha);
CREATE INDEX ix_movimientos_producto ON movimientos_inventario (producto_id);
CREATE INDEX ix_envios_factura ON envios (factura_id);
CREATE INDEX ix_envios_transportadora ON envios (transportadora_id);
CREATE INDEX ix_envios_bodega ON envios (bodega_id);
CREATE INDEX ix_envios_ciudad ON envios (ciudad_id);
CREATE INDEX ix_ordenes_proveedor ON ordenes_compra (proveedor_id);
CREATE INDEX ix_ordenes_bodega ON ordenes_compra (bodega_id);
CREATE INDEX ix_orden_detalle_orden ON orden_compra_detalle (orden_compra_id);
CREATE INDEX ix_orden_detalle_producto ON orden_compra_detalle (producto_id);
CREATE INDEX ix_garantias_detalle ON garantias (factura_detalle_id);
CREATE INDEX ix_casos_factura ON casos_soporte (factura_id);
CREATE INDEX ix_encuestas_factura ON encuestas_satisfaccion (factura_id);
CREATE INDEX ix_gastos_sucursal ON gastos_sucursal (sucursal_id);
"""

# Orden de carga: respeta las llaves foráneas.
TABLAS = (
    "regiones",
    "ciudades",
    "sucursales",
    "bodegas",
    "categorias",
    "proveedores",
    "productos",
    "clientes",
    "empleados",
    "medios_pago",
    "promociones",
    "facturas",
    "factura_detalle",
    "pagos",
    "devoluciones",
    "inventario",
    "movimientos_inventario",
    "metas_ventas",
    "transportadoras",
    "envios",
    "ordenes_compra",
    "orden_compra_detalle",
    "garantias",
    "casos_soporte",
    "encuestas_satisfaccion",
    "gastos_sucursal",
)


def crear_esquema(conn: sqlite3.Connection) -> None:
    """Crea las 26 tablas, la vista `catalogo` y los índices en una conexión SQLite."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(DDL)
