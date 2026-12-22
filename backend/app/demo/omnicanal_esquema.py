"""Esquema SQLite de la demo «Comercio omnicanal» (18 tablas, ADR 0011).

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
)


def crear_esquema(conn: sqlite3.Connection) -> None:
    """Crea las 18 tablas, la vista `catalogo` y los índices en una conexión SQLite."""
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(DDL)
