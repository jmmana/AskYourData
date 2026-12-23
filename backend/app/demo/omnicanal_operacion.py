"""Compras, envíos, posventa y gastos de la demo «Comercio omnicanal».

Parte de las ventas ya generadas y usa su propia secuencia aleatoria, así que estas tablas no
cambian las demás. Los datos se explican entre sí: hay transportadoras y proveedores que incumplen
más, un envío tarde baja la calificación y las garantías se concentran en algunos proveedores.

Las compras no cuadran con `movimientos_inventario`, que resume las entradas en pocas filas.
"""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

Fila = tuple[Any, ...]

# (nombre, tipo, días prometidos, probabilidad de llegar tarde, tarifa base en COP)
TRANSPORTADORAS = [
    ("Envíos Cóndor", "NACIONAL", 3, 0.10, 14_000),
    ("Ruta Andina Cargo", "NACIONAL", 4, 0.22, 11_000),
    ("Mensajeros del Valle", "LOCAL", 2, 0.15, 9_000),
    ("Caribe Exprés", "LOCAL", 3, 0.30, 9_500),
    ("Flota propia", "PROPIA", 2, 0.06, 7_000),
]
FALLAS = ["No enciende", "Pieza rota", "Desgaste prematuro", "Armado incorrecto"]
MOTIVOS_CASO = ["Estado del pedido", "Cambio de producto", "Factura o cobro", "Uso del producto"]
CANALES_CASO = ["CHAT", "TELEFONO", "CORREO", "PRESENCIAL"]
# tipo de gasto -> valor mensual de referencia por sucursal, en COP
GASTOS = {
    "ARRIENDO": 18_000_000,
    "SERVICIOS": 4_500_000,
    "PUBLICIDAD": 6_000_000,
    "MANTENIMIENTO": 2_500_000,
    "VIGILANCIA": 5_200_000,
}
ORDENES_POR_DIA = 2


def generar_operacion(
    seed: int, inicio: date, hasta: date, datos: dict[str, list[Fila]]
) -> dict[str, list[Fila]]:
    """Las 8 tablas de operación, a partir de las ventas ya generadas."""
    rng = random.Random(f"operacion-{seed}")
    ordenes, orden_detalle = _compras(rng, inicio, hasta, datos)
    envios, tarde = _envios(rng, hasta, datos)
    return {
        "transportadoras": [
            (i, nombre, tipo, dias)
            for i, (nombre, tipo, dias, _, _) in enumerate(TRANSPORTADORAS, 1)
        ],
        "envios": envios,
        "ordenes_compra": ordenes,
        "orden_compra_detalle": orden_detalle,
        "garantias": _garantias(rng, hasta, datos),
        "casos_soporte": _casos(rng, hasta, datos, tarde),
        "encuestas_satisfaccion": _encuestas(rng, hasta, datos, tarde),
        "gastos_sucursal": _gastos(rng, inicio, hasta, datos),
    }


def _iso(fecha: date, hasta: date) -> str | None:
    """La fecha, o nada si todavía no ha llegado."""
    return fecha.isoformat() if fecha <= hasta else None


def _compras(
    rng: random.Random, inicio: date, hasta: date, datos: dict[str, list[Fila]]
) -> tuple[list[Fila], list[Fila]]:
    por_proveedor: dict[int, list[Fila]] = defaultdict(list)
    for producto in datos["productos"]:
        por_proveedor[producto[2]].append(producto)
    proveedores = sorted(por_proveedor)
    incumple = {p: rng.uniform(0.05, 0.45) for p in proveedores}
    centrales = [b[0] for b in datos["bodegas"] if b[4] == "CENTRAL"]
    ordenes: list[Fila] = []
    detalle: list[Fila] = []
    for dia in range((hasta - inicio).days + 1):
        fecha = inicio + timedelta(days=dia)
        for _ in range(ORDENES_POR_DIA if fecha.weekday() < 5 else 0):
            orden_id = len(ordenes) + 1
            proveedor = rng.choice(proveedores)
            prometida = fecha + timedelta(days=rng.randint(5, 15))
            retraso = rng.randint(1, 12) if rng.random() < incumple[proveedor] else 0
            recibo = _iso(prometida + timedelta(days=retraso - rng.randint(0, 2)), hasta)
            estado = "RECIBIDA" if recibo else "PENDIENTE"
            if rng.random() < 0.04:
                recibo, estado = None, "CANCELADA"
            total = 0
            opciones = por_proveedor[proveedor]
            for producto in rng.sample(opciones, min(len(opciones), rng.randint(1, 5))):
                cantidad, costo = rng.randint(10, 120), producto[7]
                detalle.append(
                    (len(detalle) + 1, orden_id, producto[0], cantidad, costo, cantidad * costo)
                )
                total += cantidad * costo
            ordenes.append(
                (orden_id, f"OC-{fecha.year}-{orden_id:05d}", proveedor, rng.choice(centrales),
                 fecha.isoformat(), prometida.isoformat(), recibo, estado, total)
            )  # fmt: skip
    return ordenes, detalle


def _envios(
    rng: random.Random, hasta: date, datos: dict[str, list[Fila]]
) -> tuple[list[Fila], set[int]]:
    """Un envío por factura pagada en línea o mayorista; también las facturas que llegaron tarde."""
    region = {c[0]: c[1] for c in datos["ciudades"]}
    central = {region[b[2]]: b[0] for b in datos["bodegas"] if b[4] == "CENTRAL"}
    ciudad_cliente = {c[0]: c[1] for c in datos["clientes"]}
    envios: list[Fila] = []
    tarde: set[int] = set()
    for factura in datos["facturas"]:
        factura_id, canal = factura[0], factura[7]
        if canal == "TIENDA" or factura[12] != "PAGADA":
            continue
        ciudad = ciudad_cliente[factura[3]]
        transportadora = rng.choices(range(1, len(TRANSPORTADORAS) + 1), [32, 26, 16, 14, 12])[0]
        _, _, dias, falla, tarifa = TRANSPORTADORAS[transportadora - 1]
        despacho = date.fromisoformat(factura[2]) + timedelta(days=rng.randint(0, 2))
        if despacho > hasta:
            continue  # todavía no sale de la bodega
        prometida = despacho + timedelta(days=dias)
        if rng.random() < falla:
            llegada = prometida + timedelta(days=rng.randint(1, 9))
        else:
            llegada = despacho + timedelta(days=rng.randint(1, dias))
        entrega = _iso(llegada, hasta)
        estado = "ENTREGADO" if entrega else "EN_CAMINO"
        if entrega and rng.random() < 0.02:
            entrega, estado = None, "NO_ENTREGADO"
        if entrega and llegada > prometida:
            tarde.add(factura_id)
        recargo = 4 if canal == "MAYORISTA" else 1
        costo = round(tarifa * recargo * rng.uniform(0.8, 1.6) / 100) * 100
        envios.append(
            (len(envios) + 1, factura_id, transportadora, central[region[ciudad]], ciudad,
             despacho.isoformat(), prometida.isoformat(), entrega, estado, costo, factura[4])
        )  # fmt: skip
    return envios, tarde


def _garantias(rng: random.Random, hasta: date, datos: dict[str, list[Fila]]) -> list[Fila]:
    facturas = {f[0]: f for f in datos["facturas"]}
    productos = {p[0]: p for p in datos["productos"]}
    tasa = {p[0]: rng.choice([0.01, 0.02, 0.03, 0.09]) for p in datos["proveedores"]}
    filas: list[Fila] = []
    for linea in datos["factura_detalle"]:
        factura, producto = facturas[linea[1]], productos[linea[2]]
        if factura[12] != "PAGADA" or rng.random() >= tasa[producto[2]]:
            continue
        fecha = date.fromisoformat(factura[2]) + timedelta(days=rng.randint(10, 300))
        if fecha > hasta:
            continue
        estado = rng.choices(["APROBADA", "RECHAZADA", "EN_REVISION"], [72, 20, 8])[0]
        costo = round(producto[7] * rng.uniform(0.2, 1.0) / 100) * 100
        filas.append(
            (len(filas) + 1, linea[0], fecha.isoformat(), rng.choice(FALLAS), estado,
             costo if estado == "APROBADA" else 0, linea[6])
        )  # fmt: skip
    return filas


def _casos(
    rng: random.Random, hasta: date, datos: dict[str, list[Fila]], tarde: set[int]
) -> list[Fila]:
    filas: list[Fila] = []
    for factura in datos["facturas"]:
        demorada = factura[0] in tarde
        if factura[12] == "ANULADA" or rng.random() >= (0.35 if demorada else 0.07):
            continue
        fecha = date.fromisoformat(factura[2]) + timedelta(days=rng.randint(1, 20))
        if fecha > hasta:
            continue
        motivo = MOTIVOS_CASO[0] if demorada else rng.choice(MOTIVOS_CASO)
        prioridad = rng.choices(["ALTA", "MEDIA", "BAJA"], [15, 50, 35])[0]
        limite = {"ALTA": 3, "MEDIA": 7, "BAJA": 15}[prioridad]
        cierre = _iso(fecha + timedelta(days=rng.randint(0, limite)), hasta)
        filas.append(
            (len(filas) + 1, factura[0], fecha.isoformat(), rng.choice(CANALES_CASO), motivo,
             prioridad, "CERRADO" if cierre else "ABIERTO", cierre, factura[4])
        )  # fmt: skip
    return filas


def _encuestas(
    rng: random.Random, hasta: date, datos: dict[str, list[Fila]], tarde: set[int]
) -> list[Fila]:
    filas: list[Fila] = []
    for factura in datos["facturas"]:
        if factura[12] != "PAGADA" or rng.random() >= 0.25:
            continue
        fecha = date.fromisoformat(factura[2]) + timedelta(days=rng.randint(2, 12))
        if fecha > hasta:
            continue
        pesos = [25, 30, 25, 15, 5] if factura[0] in tarde else [3, 5, 14, 38, 40]
        calificacion = rng.choices([1, 2, 3, 4, 5], pesos)[0]
        recomienda = min(10, max(0, calificacion * 2 + rng.randint(-1, 1)))
        filas.append(
            (len(filas) + 1, factura[0], fecha.isoformat(), calificacion, recomienda, factura[4])
        )
    return filas


def _gastos(
    rng: random.Random, inicio: date, hasta: date, datos: dict[str, list[Fila]]
) -> list[Fila]:
    filas: list[Fila] = []
    for sucursal in datos["sucursales"]:
        tamano = rng.uniform(0.6, 1.6)
        # La tienda en línea no paga local.
        tipos = [t for t in GASTOS if sucursal[3] != "virtual" or t in ("SERVICIOS", "PUBLICIDAD")]
        mes = inicio.replace(day=1)
        while mes <= hasta:
            for tipo in tipos:
                variacion = 1.0 if tipo == "ARRIENDO" else rng.uniform(0.75, 1.3)
                valor = round(GASTOS[tipo] * tamano * variacion / 10_000) * 10_000
                filas.append((len(filas) + 1, sucursal[0], mes.isoformat(), tipo, valor))
            mes = (mes.replace(day=28) + timedelta(days=4)).replace(day=1)
    return filas
