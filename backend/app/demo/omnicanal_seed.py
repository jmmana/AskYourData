"""Generador reproducible de la demo «Comercio omnicanal» (26 tablas, ADR 0011).

Uso (desde `backend/`):

    uv run python -m app.demo.seed --dataset omnicanal --out demo/omnicanal.db --seed 42

El mismo `--seed` y la misma fecha final (`--hasta`) producen exactamente los mismos datos
(incluso el mismo archivo). No usa red. Los datos personales son ficticios (correos con el
dominio reservado `example.com`) y los montos son pesos colombianos (COP) enteros.

La ventana de datos son los `DIAS_VENTANA` días que terminan en `--hasta` (por defecto, hoy).
Volumen por defecto: 20 000 facturas, ~42 000 líneas, ~32 000 movimientos de inventario;
se genera en menos de 2 segundos y el `.db` pesa unos 9 MB (ver docs/DEMO_OMNICANAL.md).
"""

from __future__ import annotations

import random
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path
from typing import Any

from app.demo.omnicanal_esquema import TABLAS, crear_esquema
from app.demo.omnicanal_operacion import generar_operacion

DIAS_VENTANA = 730
NUM_FACTURAS = 20_000
NUM_CLIENTES = 3_000
NUM_PROVEEDORES = 24
IVA_PORCENTAJE = 19
# Parte de las compras en tienda y en línea que hace una empresa (el mayorista es solo de empresas).
PARTE_EMPRESA = 0.1

# región -> ciudades
GEOGRAFIA: dict[str, list[str]] = {
    "Andina": ["Bogotá", "Medellín", "Bucaramanga", "Manizales"],
    "Caribe": ["Barranquilla", "Cartagena", "Santa Marta"],
    "Pacífica": ["Cali", "Pasto", "Buenaventura"],
    "Orinoquía": ["Villavicencio", "Yopal"],
}
# Ciudades con más de una tienda física (el resto tiene una).
CIUDADES_GRANDES = {"Bogotá": 3, "Medellín": 2, "Cali": 2, "Barranquilla": 2}
PESO_CIUDAD = {"Bogotá": 40, "Medellín": 22, "Cali": 16, "Barranquilla": 10, "Cartagena": 6}

# Catálogo de 4 niveles: raíz -> subcategoría -> grupo -> líneas (hojas), con rango de precios.
ARBOL: dict[str, tuple[str, int, int, dict[str, dict[str, list[str]]]]] = {
    "Tecnología": (
        "TEC",
        80_000,
        4_500_000,
        {
            "Computación": {
                "Portátiles": ["Ultraligeros", "Gamer", "Empresariales"],
                "Periféricos": ["Teclados", "Ratones", "Monitores"],
            },
            "Telefonía": {
                "Celulares": ["Gama alta", "Gama media", "Gama básica"],
                "Accesorios móviles": ["Cargadores", "Fundas", "Audífonos"],
            },
        },
    ),
    "Hogar": (
        "HOG",
        25_000,
        2_800_000,
        {
            "Electrodomésticos": {
                "Cocina": ["Licuadoras", "Freidoras de aire", "Cafeteras"],
                "Lavandería": ["Lavadoras", "Secadoras", "Planchas"],
            },
            "Muebles": {
                "Sala": ["Sofás", "Mesas de centro", "Estantes"],
                "Dormitorio": ["Camas", "Colchones", "Closets"],
            },
        },
    ),
    "Moda": (
        "MOD",
        30_000,
        650_000,
        {
            "Ropa": {
                "Mujer": ["Blusas", "Jeans", "Vestidos"],
                "Hombre": ["Camisas", "Pantalones", "Chaquetas"],
            },
            "Calzado": {
                "Deportivo": ["Running", "Fútbol", "Gimnasio"],
                "Casual": ["Mocasines", "Botas", "Sandalias"],
            },
        },
    ),
}
MARCAS = ["Andina", "Nevado", "Costeña", "Altamira", "Quimbaya", "Zafiro", "Delta", "Aurora"]
MODELOS = ["Básico", "Plus", "Pro"]

MEDIOS_PAGO = [
    ("Efectivo", "EFECTIVO"),
    ("Tarjeta débito", "TARJETA"),
    ("Tarjeta crédito", "TARJETA"),
    ("PSE", "TRANSFERENCIA"),
    ("Transferencia bancaria", "TRANSFERENCIA"),
    ("Billetera digital", "DIGITAL"),
]
PESOS_MEDIO = [20, 22, 28, 12, 8, 10]
MOTIVOS_DEVOLUCION = ["Producto defectuoso", "No era lo esperado", "Talla o tamaño", "Retracto"]

# (nombre, tipo, porcentaje, mes_inicio, dia_inicio, duración en días)
CAMPANAS = [
    ("Día sin IVA", "FECHA_ESPECIAL", 19, 6, 20, 3),
    ("Mitad de año", "TEMPORADA", 15, 6, 28, 10),
    ("Black Friday", "FECHA_ESPECIAL", 30, 11, 24, 5),
    ("Navidad", "TEMPORADA", 20, 12, 10, 14),
    ("Liquidación de enero", "LIQUIDACION", 25, 1, 8, 15),
]
TEMPORADA = {1: 0.9, 2: 0.85, 3: 0.9, 6: 1.15, 7: 1.0, 11: 1.4, 12: 1.7}

NOMBRES = [
    "Camila", "Andrés", "Valentina", "Juan", "Laura", "Santiago", "Daniela", "Mateo",
    "Sofía", "Sebastián", "Isabella", "Felipe", "Natalia", "Nicolás", "Paula", "David",
    "María", "Carlos", "Luisa", "Jorge", "Carolina", "Diego", "Alejandra", "Julián",
]  # fmt: skip
APELLIDOS = [
    "Rodríguez", "Gómez", "López", "Martínez", "García", "Hernández", "Ramírez", "Torres",
    "Vargas", "Castro", "Rojas", "Moreno", "Jiménez", "Ortiz", "Silva", "Cardona",
    "Ospina", "Mejía", "Cárdenas", "Pardo", "Quintero", "Salazar", "Herrera", "Pineda",
]  # fmt: skip
PALABRAS_EMPRESA = [
    "Andes", "Horizonte", "Delta", "Cumbre", "Nova", "Altiplano", "Aurora", "Pacífico",
    "Caribe", "Zafiro", "Orión", "Solaris", "Meridiano",
]  # fmt: skip
SECTORES = ["Soluciones", "Servicios", "Inversiones", "Comercializadora", "Distribuciones"]

Fila = tuple[Any, ...]


def _redondear(valor: float, paso: int = 100) -> int:
    return max(paso, int(round(valor / paso)) * paso)


def _geografia(rng: random.Random) -> dict[str, list[Fila]]:
    regiones: list[Fila] = []
    ciudades: list[Fila] = []
    sucursales: list[Fila] = []
    bodegas: list[Fila] = []
    ciudad_region: dict[int, int] = {}
    for region_id, (region, nombres) in enumerate(GEOGRAFIA.items(), 1):
        regiones.append((region_id, region))
        for nombre in nombres:
            ciudad_id = len(ciudades) + 1
            ciudades.append((ciudad_id, region_id, nombre))
            ciudad_region[ciudad_id] = region_id
            for n in range(CIUDADES_GRANDES.get(nombre, 1)):
                tipo = "outlet" if (ciudad_id + n) % 5 == 0 else "tienda"
                sucursal_id = len(sucursales) + 1
                abierta = date(2012, 1, 1) + timedelta(days=rng.randint(0, 3_650))
                sucursales.append(
                    (sucursal_id, ciudad_id, f"{nombre} {tipo.capitalize()} {n + 1}", tipo,
                     abierta.isoformat())
                )  # fmt: skip
                bodegas.append(
                    (len(bodegas) + 1, sucursal_id, ciudad_id, f"Bodega {nombre} {n + 1}", "TIENDA")
                )
    # Sucursal virtual (canal en línea) en Bogotá.
    virtual_id = len(sucursales) + 1
    sucursales.append((virtual_id, 1, "Tienda en línea", "virtual", "2018-03-01"))
    # Una bodega central por región (surte el canal en línea y el mayorista).
    for region_id, region in enumerate(GEOGRAFIA, 1):
        ciudad_id = next(c[0] for c in ciudades if c[1] == region_id)
        bodegas.append(
            (len(bodegas) + 1, None, ciudad_id, f"Centro de distribución {region}", "CENTRAL")
        )
    return {
        "regiones": regiones,
        "ciudades": ciudades,
        "sucursales": sucursales,
        "bodegas": bodegas,
    }


def _categorias() -> tuple[list[Fila], list[tuple[int, str, int, int]]]:
    """Devuelve las filas de categorías y las hojas (id, prefijo SKU, precio mínimo, máximo)."""
    filas: list[Fila] = []
    hojas: list[tuple[int, str, int, int]] = []
    for raiz, (prefijo, minimo, maximo, subs) in ARBOL.items():
        raiz_id = len(filas) + 1
        filas.append((raiz_id, None, raiz, 1))
        for sub, grupos in subs.items():
            sub_id = len(filas) + 1
            filas.append((sub_id, raiz_id, sub, 2))
            for grupo, lineas in grupos.items():
                grupo_id = len(filas) + 1
                filas.append((grupo_id, sub_id, grupo, 3))
                for linea in lineas:
                    hoja_id = len(filas) + 1
                    filas.append((hoja_id, grupo_id, linea, 4))
                    hojas.append((hoja_id, prefijo, minimo, maximo))
    return filas, hojas


def _empleados(rng: random.Random, geo: dict[str, list[Fila]]) -> list[Fila]:
    """Director → gerentes regionales → gerentes de sucursal → vendedores (4 niveles)."""
    filas: list[Fila] = []

    def nuevo(sucursal_id: int, jefe_id: int | None, cargo: str, ingreso: date) -> int:
        id_ = len(filas) + 1
        nombre = f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)} {rng.choice(APELLIDOS)}"
        filas.append((id_, sucursal_id, jefe_id, nombre, cargo, ingreso.isoformat()))
        return id_

    def ingreso() -> date:
        return date(2014, 1, 1) + timedelta(days=rng.randint(0, 3_800))

    ciudad_region = {c[0]: c[1] for c in geo["ciudades"]}
    director = nuevo(1, None, "Director comercial", date(2014, 1, 15))
    regional: dict[int, int] = {}
    for sucursal in geo["sucursales"]:
        region_id = ciudad_region[sucursal[1]]
        if region_id not in regional:
            regional[region_id] = nuevo(sucursal[0], director, "Gerente regional", ingreso())
    for sucursal in geo["sucursales"]:
        gerente = nuevo(
            sucursal[0], regional[ciudad_region[sucursal[1]]], "Gerente de sucursal", ingreso()
        )
        cantidad = 3 if sucursal[3] == "virtual" else rng.randint(3, 6)
        for _ in range(cantidad):
            nuevo(sucursal[0], gerente, "Asesor de ventas", ingreso())
    return filas


def _productos(
    rng: random.Random, hojas: list[tuple[int, str, int, int]], nombres_hoja: dict[int, str]
) -> list[Fila]:
    filas: list[Fila] = []
    for hoja_id, prefijo, minimo, maximo in hojas:
        for marca in rng.sample(MARCAS, 3):
            for modelo in MODELOS[:2]:
                id_ = len(filas) + 1
                precio = _redondear(rng.uniform(minimo, maximo), 1_000)
                costo = _redondear(precio * rng.uniform(0.55, 0.8), 100)
                sku = f"{prefijo}-{id_:04d}"
                nombre = f"{nombres_hoja[hoja_id]} {marca} {modelo}"
                proveedor = rng.randint(1, NUM_PROVEEDORES)
                filas.append((id_, hoja_id, proveedor, sku, nombre, marca, precio, costo))
    return filas


def _proveedores(rng: random.Random, n_ciudades: int) -> list[Fila]:
    filas: list[Fila] = []
    for i in range(1, NUM_PROVEEDORES + 1):
        nombre = f"{rng.choice(SECTORES)} {rng.choice(PALABRAS_EMPRESA)} S.A.S."
        filas.append((i, rng.randint(1, n_ciudades), f"{nombre} {i}", f"900{i:06d}-{i % 10}"))
    return filas


def _clientes(
    rng: random.Random, geo: dict[str, list[Fila]], inicio: date, hasta: date
) -> list[Fila]:
    ciudades = [c[0] for c in geo["ciudades"]]
    nombre_ciudad = {c[0]: c[2] for c in geo["ciudades"]}
    pesos = [PESO_CIUDAD.get(nombre_ciudad[c], 3) for c in ciudades]
    dias = (hasta - inicio).days
    filas: list[Fila] = []
    for i in range(1, NUM_CLIENTES + 1):
        ciudad = rng.choices(ciudades, pesos)[0]
        if rng.random() < 0.12:
            nombre = f"{rng.choice(SECTORES)} {rng.choice(PALABRAS_EMPRESA)} {i} S.A.S."
            documento = f"9{rng.randint(0, 99_999_999):08d}-{rng.randint(0, 9)}"
            segmento = "EMPRESA"
        else:
            nombre = f"{rng.choice(NOMBRES)} {rng.choice(APELLIDOS)} {rng.choice(APELLIDOS)}"
            documento = str(rng.randint(10_000_000, 1_999_999_999))
            segmento = "PERSONA"
        email = f"cliente{i:05d}@example.com" if rng.random() < 0.9 else None
        creado = (
            inicio
            - timedelta(days=rng.randint(0, 900))
            + timedelta(days=rng.randint(0, dias) if rng.random() < 0.4 else 0)
        )
        filas.append(
            (i, ciudad, nombre, documento, email, segmento, min(creado, hasta).isoformat())
        )
    return filas


def _promociones(inicio: date, hasta: date) -> list[Fila]:
    filas: list[Fila] = []
    for anio in range(inicio.year, hasta.year + 1):
        for nombre, tipo, pct, mes, dia, duracion in CAMPANAS:
            desde = date(anio, mes, dia)
            fin = desde + timedelta(days=duracion - 1)
            if fin >= inicio and desde <= hasta:
                filas.append(
                    (
                        len(filas) + 1,
                        f"{nombre} {anio}",
                        tipo,
                        pct,
                        desde.isoformat(),
                        fin.isoformat(),
                    )
                )
    return filas


def _generar_datos(seed: int, hasta: date, n_facturas: int) -> dict[str, list[Fila]]:
    rng = random.Random(seed)
    inicio = hasta - timedelta(days=DIAS_VENTANA - 1)
    geo = _geografia(rng)
    cat_filas, hojas = _categorias()
    nombres_hoja = {f[0]: f[2] for f in cat_filas}
    proveedores = _proveedores(rng, len(geo["ciudades"]))
    productos = _productos(rng, hojas, nombres_hoja)
    clientes = _clientes(rng, geo, inicio, hasta)
    empleados = _empleados(rng, geo)
    promociones = _promociones(inicio, hasta)
    medios = [(i, n, t) for i, (n, t) in enumerate(MEDIOS_PAGO, 1)]

    sucursales = geo["sucursales"]
    virtual_id = next(s[0] for s in sucursales if s[3] == "virtual")
    fisicas = [s[0] for s in sucursales if s[3] != "virtual"]
    nombre_ciudad = {c[0]: c[2] for c in geo["ciudades"]}
    ciudad_region = {c[0]: c[1] for c in geo["ciudades"]}
    peso_sucursal = [PESO_CIUDAD.get(nombre_ciudad[sucursales[s - 1][1]], 3) for s in fisicas]
    vendedores: dict[int, list[int]] = defaultdict(list)
    for e in empleados:
        if e[4] == "Asesor de ventas":
            vendedores[e[1]].append(e[0])
    # Bodega de cada sucursal física y bodega central por región.
    bodega_sucursal = {b[1]: b[0] for b in geo["bodegas"] if b[1] is not None}
    central_region = {ciudad_region[b[2]]: b[0] for b in geo["bodegas"] if b[4] == "CENTRAL"}

    clientes_persona = [c[0] for c in clientes if c[5] == "PERSONA"]
    clientes_empresa = [c[0] for c in clientes if c[5] == "EMPRESA"]
    ciudad_cliente = {c[0]: c[1] for c in clientes}

    n_productos = len(productos)
    precio = {p[0]: p[6] for p in productos}
    acum_producto = list(accumulate(1.0 / (i + 1) ** 0.6 for i in range(n_productos)))
    orden_productos = list(range(1, n_productos + 1))
    rng.shuffle(orden_productos)

    dias = [inicio + timedelta(days=i) for i in range(DIAS_VENTANA)]
    acum_dias = list(
        accumulate((1.3 if d.weekday() >= 5 else 1.0) * TEMPORADA.get(d.month, 1.0) for d in dias)
    )
    fechas = sorted(rng.choices(dias, cum_weights=acum_dias, k=n_facturas))
    promo_vigentes: dict[date, list[Fila]] = defaultdict(list)
    for p in promociones:
        d = date.fromisoformat(p[4])
        while d <= date.fromisoformat(p[5]):
            promo_vigentes[d].append(p)
            d += timedelta(days=1)

    facturas: list[Fila] = []
    detalle: list[Fila] = []
    pagos: list[Fila] = []
    devoluciones: list[Fila] = []
    # (bodega, producto) -> [unidades vendidas, mes -> unidades]
    ventas_bodega: dict[tuple[int, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    devuelto: list[tuple[int, int, str, int]] = []
    ventas_mes: dict[tuple[int, str], int] = defaultdict(int)

    for factura_id, fecha in enumerate(fechas, 1):
        canal = rng.choices(["TIENDA", "ONLINE", "MAYORISTA"], [60, 28, 12])[0]
        if canal == "MAYORISTA":
            cliente_id = rng.choice(clientes_empresa)
            sucursal_id = rng.choices(fisicas, peso_sucursal)[0]
        elif canal == "ONLINE":
            cliente_id = rng.choice(clientes_persona)
            sucursal_id = virtual_id
        else:
            cliente_id = rng.choice(clientes_persona)
            sucursal_id = rng.choices(fisicas, peso_sucursal)[0]
        empleado_id = rng.choice(vendedores[sucursal_id]) if canal != "ONLINE" else None
        if canal == "TIENDA":
            bodega_id = bodega_sucursal[sucursal_id]
        else:
            bodega_id = central_region[ciudad_region[ciudad_cliente[cliente_id]]]

        lineas = rng.choices([1, 2, 3, 4, 5], [40, 30, 15, 10, 5])[0]
        elegidos: list[int] = []
        while len(elegidos) < lineas:
            idx = bisect_right(acum_producto, rng.random() * acum_producto[-1])
            producto_id = orden_productos[min(idx, n_productos - 1)]
            if producto_id not in elegidos:
                elegidos.append(producto_id)
        subtotal = 0
        mes = fecha.replace(day=1).isoformat()
        fecha_iso = fecha.isoformat()
        lineas_factura: list[tuple[int, int, int, int]] = []
        for producto_id in elegidos:
            if canal == "MAYORISTA":
                cantidad = rng.randint(5, 30)
                unitario = _redondear(precio[producto_id] * 0.9, 10)
            else:
                cantidad = rng.choices([1, 2, 3], [70, 22, 8])[0]
                unitario = precio[producto_id]
            total_linea = cantidad * unitario
            detalle_id = len(detalle) + 1
            detalle.append(
                (detalle_id, factura_id, producto_id, cantidad, unitario, total_linea, sucursal_id)
            )
            lineas_factura.append((detalle_id, producto_id, cantidad, unitario))
            subtotal += total_linea

        estado = rng.choices(["PAGADA", "PENDIENTE", "ANULADA"], [91, 3, 6])[0]
        promo = None
        vigentes = promo_vigentes.get(fecha)
        if vigentes and canal != "MAYORISTA" and rng.random() < 0.55:
            promo = rng.choice(vigentes)
        descuento = subtotal * promo[3] // 100 if promo else 0
        impuesto = (subtotal - descuento) * IVA_PORCENTAJE // 100
        total = subtotal - descuento + impuesto
        facturas.append(
            (factura_id, f"FV-{fecha.year}-{factura_id:07d}", fecha_iso, cliente_id, sucursal_id,
             empleado_id, promo[0] if promo else None, canal, subtotal, descuento, impuesto,
             total, estado)
        )  # fmt: skip
        if estado == "ANULADA":
            continue
        ventas_mes[(sucursal_id, mes)] += total
        for _, producto_id, cantidad, _ in lineas_factura:
            ventas_bodega[(bodega_id, producto_id)][mes] += cantidad
        if estado == "PENDIENTE":
            continue
        # Pagos: uno o dos medios; el último absorbe el resto para que sumen el total.
        medio = rng.choices(range(1, len(medios) + 1), PESOS_MEDIO)[0]
        if total > 400_000 and rng.random() < 0.18:
            primero = _redondear(total * rng.uniform(0.3, 0.7), 100)
            otro = rng.choices(range(1, len(medios) + 1), PESOS_MEDIO)[0]
            pagos.append((len(pagos) + 1, factura_id, medio, fecha_iso, primero, sucursal_id))
            pagos.append(
                (len(pagos) + 1, factura_id, otro, fecha_iso, total - primero, sucursal_id)
            )
        else:
            pagos.append((len(pagos) + 1, factura_id, medio, fecha_iso, total, sucursal_id))
        for detalle_id, producto_id, cantidad, unitario in lineas_factura:
            tasa = 0.09 if canal == "ONLINE" else 0.04
            fecha_dev = fecha + timedelta(days=rng.randint(1, 30))
            if rng.random() < tasa and fecha_dev <= hasta:
                cant_dev = rng.randint(1, cantidad)
                devoluciones.append(
                    (len(devoluciones) + 1, detalle_id, fecha_dev.isoformat(), cant_dev,
                     rng.choice(MOTIVOS_DEVOLUCION), cant_dev * unitario, sucursal_id)
                )  # fmt: skip
                devuelto.append((bodega_id, producto_id, fecha_dev.isoformat(), cant_dev))

    facturas = _compras_de_empresas(seed, facturas, clientes, ciudad_region)
    inventario, movimientos = _inventario(
        rng, ventas_bodega, devuelto, geo, productos, inicio, hasta
    )
    metas = _metas(rng, sucursales, ventas_mes, inicio, hasta)

    datos: dict[str, list[Fila]] = {
        "regiones": geo["regiones"],
        "ciudades": geo["ciudades"],
        "sucursales": sucursales,
        "bodegas": geo["bodegas"],
        "categorias": cat_filas,
        "proveedores": proveedores,
        "productos": productos,
        "clientes": clientes,
        "empleados": empleados,
        "medios_pago": medios,
        "promociones": promociones,
        "facturas": facturas,
        "factura_detalle": detalle,
        "pagos": pagos,
        "devoluciones": devoluciones,
        "inventario": inventario,
        "movimientos_inventario": movimientos,
        "metas_ventas": metas,
    }
    return datos | generar_operacion(seed, inicio, hasta, datos)


def _compras_de_empresas(
    seed: int, facturas: list[Fila], clientes: list[Fila], ciudad_region: dict[int, int]
) -> list[Fila]:
    """Pasa a empresas una parte de las compras en tienda y en línea.

    La empresa es de la misma región que el cliente anterior, así la bodega que surtió la compra
    sigue siendo la correcta. Con su propia secuencia aleatoria: lo demás no cambia.
    """
    rng = random.Random(f"empresas-{seed}")
    region = {c[0]: ciudad_region[c[1]] for c in clientes}
    empresas: dict[int, list[int]] = defaultdict(list)
    for cliente in clientes:
        if cliente[5] == "EMPRESA":
            empresas[region[cliente[0]]].append(cliente[0])
    filas: list[Fila] = []
    for factura in facturas:
        opciones = empresas[region[factura[3]]]
        if factura[7] != "MAYORISTA" and opciones and rng.random() < PARTE_EMPRESA:
            factura = (*factura[:3], rng.choice(opciones), *factura[4:])
        filas.append(factura)
    return filas


def _fin_de_mes(mes_iso: str, hasta: date) -> date:
    primero = date.fromisoformat(mes_iso)
    siguiente = (primero.replace(day=28) + timedelta(days=4)).replace(day=1)
    return min(siguiente - timedelta(days=1), hasta)


def _inventario(
    rng: random.Random,
    ventas_bodega: dict[tuple[int, int], dict[str, int]],
    devuelto: list[tuple[int, int, str, int]],
    geo: dict[str, list[Fila]],
    productos: list[Fila],
    inicio: date,
    hasta: date,
) -> tuple[list[Fila], list[Fila]]:
    """Existencias coherentes: stock = entradas + devoluciones - salidas, nunca negativo.

    Cada par (bodega, producto) vendido recibe una entrada inicial que cubre sus ventas más un
    colchón, salidas mensuales agregadas y devoluciones; además, las bodegas guardan algunos
    productos sin ventas.
    """
    pares: dict[tuple[int, int], dict[str, int]] = {k: dict(v) for k, v in ventas_bodega.items()}
    for bodega in geo["bodegas"]:
        extra = 0.25 if bodega[4] == "TIENDA" else 0.5
        for p in productos:
            if (bodega[0], p[0]) not in pares and rng.random() < extra:
                pares[(bodega[0], p[0])] = {}
    dev_por_par: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for bodega_id, producto_id, fecha, cantidad in devuelto:
        dev_por_par[(bodega_id, producto_id)].append((fecha, cantidad))

    inventario: list[Fila] = []
    movimientos: list[Fila] = []
    inicio_iso = inicio.isoformat()
    for (bodega_id, producto_id), por_mes in sorted(pares.items()):
        vendido = sum(por_mes.values())
        colchon = rng.randint(5, 60)
        existencias = vendido + colchon
        movimientos.append(
            (len(movimientos) + 1, bodega_id, producto_id, inicio_iso, "ENTRADA", existencias)
        )
        for mes in sorted(por_mes):
            fecha = _fin_de_mes(mes, hasta).isoformat()
            movimientos.append(
                (len(movimientos) + 1, bodega_id, producto_id, fecha, "SALIDA", por_mes[mes])
            )
        existencias -= vendido
        for fecha, cantidad in dev_por_par.get((bodega_id, producto_id), []):
            movimientos.append(
                (len(movimientos) + 1, bodega_id, producto_id, fecha, "DEVOLUCION", cantidad)
            )
            existencias += cantidad
        if rng.random() < 0.3:  # reposición reciente
            reposicion = rng.randint(10, 80)
            fecha = (hasta - timedelta(days=rng.randint(0, 30))).isoformat()
            movimientos.append(
                (len(movimientos) + 1, bodega_id, producto_id, fecha, "ENTRADA", reposicion)
            )
            existencias += reposicion
        minimo = rng.randint(5, 40)
        inventario.append((bodega_id, producto_id, existencias, minimo))
    return inventario, movimientos


def _metas(
    rng: random.Random,
    sucursales: list[Fila],
    ventas_mes: dict[tuple[int, str], int],
    inicio: date,
    hasta: date,
) -> list[Fila]:
    """Meta mensual por sucursal: ventas del mes ± 15 % (sin ventas, una base del promedio)."""
    meses: list[str] = []
    d = inicio.replace(day=1)
    while d <= hasta:
        meses.append(d.isoformat())
        d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    filas: list[Fila] = []
    for s in sucursales:
        historial = [ventas_mes.get((s[0], m), 0) for m in meses]
        base = max(sum(historial) // max(len(historial), 1), 1_000_000)
        for m, vendido in zip(meses, historial, strict=True):
            referencia = vendido or base
            filas.append((s[0], m, _redondear(referencia * rng.uniform(0.85, 1.15), 10_000)))
    return filas


def generar(
    out: Path, seed: int = 42, hasta: date | None = None, facturas: int = NUM_FACTURAS
) -> dict[str, int]:
    """Genera la base «Comercio omnicanal» en `out` (la reemplaza) y devuelve filas por tabla."""
    if facturas < NUM_CLIENTES // 10:
        raise ValueError("`facturas` es demasiado pequeño para el catálogo de clientes")
    datos = _generar_datos(seed, hasta or date.today(), facturas)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    conn = sqlite3.connect(out)
    try:
        crear_esquema(conn)
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        for tabla in TABLAS:
            filas = datos[tabla]
            marcas = ", ".join("?" * len(filas[0]))
            conn.executemany(f"INSERT INTO {tabla} VALUES ({marcas})", filas)
        conn.commit()
    finally:
        conn.close()
    return {t: len(datos[t]) for t in TABLAS}
