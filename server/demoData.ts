import fs from "node:fs";
import path from "node:path";
import * as yaml from "js-yaml";
import type { SemanticModel } from "./types.ts";

export interface SucursalRow {
  id: number;
  nombre: string;
  ciudad: string;
  region: string;
  abierta_desde: string;
}

export interface ProductoRow {
  id: number;
  sku: string;
  nombre: string;
  categoria: string;
  marca: string;
  precio_lista: number;
}

export interface ClienteRow {
  id: number;
  nombre: string;
  documento: string;
  email: string | null;
  segmento: "PERSONA" | "EMPRESA";
  ciudad: string;
  creado_en: string;
}

export interface FacturaRow {
  id: number;
  numero: string;
  fecha: string;
  cliente_id: number;
  sucursal_id: number;
  canal: "TIENDA" | "ONLINE" | "MAYORISTA";
  subtotal: number;
  descuento: number;
  impuesto: number;
  total: number;
  estado: "PAGADA" | "PENDIENTE" | "ANULADA";
}

export interface FacturaDetalleRow {
  id: number;
  factura_id: number;
  producto_id: number;
  cantidad: number;
  precio_unitario: number;
  total_linea: number;
}

export interface VentaDiariaRow {
  fecha: string;
  sucursal_id: number;
  canal: "TIENDA" | "ONLINE" | "MAYORISTA";
  total_ventas: number;
  num_facturas: number;
  unidades: number;
}

export interface VentaMensualRow {
  mes: string;
  sucursal_id: number;
  total_ventas: number;
  num_facturas: number;
  unidades: number;
}

export interface VentasDataset {
  sucursales: SucursalRow[];
  productos: ProductoRow[];
  clientes: ClienteRow[];
  facturas: FacturaRow[];
  factura_detalle: FacturaDetalleRow[];
  ventas_diarias: VentaDiariaRow[];
  ventas_mensuales: VentaMensualRow[];
}

function createRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randInt(rng: () => number, min: number, max: number): number {
  return Math.floor(rng() * (max - min + 1)) + min;
}

function choice<T>(rng: () => number, arr: readonly T[]): T {
  return arr[Math.floor(rng() * arr.length)]!;
}

function weightedChoice<T>(rng: () => number, arr: readonly T[], weights: readonly number[]): T {
  const total = weights.reduce((s, w) => s + w, 0);
  let r = rng() * total;
  for (let i = 0; i < arr.length; i++) {
    r -= weights[i]!;
    if (r <= 0) return arr[i]!;
  }
  return arr[arr.length - 1]!;
}

const SUCURSALES_DEF: [string, string, string, string, number][] = [
  ["Bogotá Andino", "Bogotá", "Andina", "2018-03-15", 1.6],
  ["Bogotá Unicentro", "Bogotá", "Andina", "2019-08-01", 1.4],
  ["Bogotá Titán", "Bogotá", "Andina", "2021-11-20", 1.0],
  ["Medellín El Tesoro", "Medellín", "Andina", "2019-05-10", 1.3],
  ["Cali Chipichape", "Cali", "Pacífico", "2020-02-07", 1.0],
  ["Barranquilla Buenavista", "Barranquilla", "Caribe", "2022-04-29", 0.9],
];

const CANALES = ["TIENDA", "ONLINE", "MAYORISTA"] as const;
const PESOS_CANAL = [62, 28, 10];
const ESTADOS = ["PAGADA", "PENDIENTE", "ANULADA"] as const;
const PESOS_ESTADO = [90, 4, 6];

const CATALOGO_PRODUCTOS: Record<
  string,
  [string, string, string[], string[], number, number]
> = {
  Celulares: [
    "CEL",
    "Celular",
    ["Samsung", "Xiaomi", "Motorola", "Apple"],
    ["A15", "A35", "Note 12", "Edge 40", "Pro 128GB", "Plus 256GB", "Ultra 512GB"],
    600_000,
    5_500_000,
  ],
  Portátiles: [
    "POR",
    "Portátil",
    ["Lenovo", "HP", "Asus", "Acer"],
    ["IdeaBook 14", "Pavilion 15", "VivoBook 15", "Aspire 5", "Gamer 16", "Pro 14", "Air 13"],
    1_400_000,
    7_500_000,
  ],
  Tablets: [
    "TAB",
    "Tablet",
    ["Samsung", "Lenovo", "Apple", "Huawei"],
    ["Lite 8", "Tab 10", "Tab 11", "Plus 12", "Pro 11", "Kids 7", "Max 13"],
    400_000,
    4_500_000,
  ],
  Audio: [
    "AUD",
    "Audífonos",
    ["Sony", "JBL", "Logitech", "Anker"],
    ["Básicos", "Bluetooth", "Inalámbricos", "Cancelación de ruido", "Deportivos", "Estudio", "Gamer"],
    50_000,
    1_200_000,
  ],
  Televisores: [
    "TV",
    "Televisor",
    ["LG", "Samsung", "Hisense", "TCL"],
    ['32" HD', '43" Full HD', '50" 4K', '55" 4K', '65" 4K', '55" QLED', '75" QLED'],
    900_000,
    9_000_000,
  ],
  Gaming: [
    "GAM",
    "Gaming",
    ["Sony", "Microsoft", "Nintendo", "Logitech"],
    ["Consola", "Control inalámbrico", "Volante", "Silla", "Teclado mecánico", "Mouse", "Auriculares"],
    120_000,
    3_000_000,
  ],
  Cámaras: [
    "CAM",
    "Cámara",
    ["Canon", "Nikon", "GoPro", "Sony"],
    ["Compacta", "Réflex", "Mirrorless", "Acción 4K", "Instantánea", "Seguridad WiFi", "Drone"],
    200_000,
    6_500_000,
  ],
  Accesorios: [
    "ACC",
    "Accesorio",
    ["Anker", "Logitech", "Belkin", "Kingston"],
    ["Cargador rápido", "Cable USB-C", "Funda", "Memoria 128GB", "Mouse inalámbrico", "Teclado", "Soporte"],
    15_000,
    450_000,
  ],
};

const NOMBRES = [
  "Camila", "Andrés", "Valentina", "Juan", "Laura", "Santiago", "Daniela", "Mateo",
  "Sofía", "Sebastián", "Isabella", "Felipe", "Natalia", "Nicolás", "Paula", "David",
];
const APELLIDOS = [
  "Rodríguez", "Gómez", "López", "Martínez", "García", "Hernández", "Ramírez", "Torres",
  "Vargas", "Castro", "Rojas", "Moreno", "Jiménez", "Ortiz", "Silva", "Cardona",
];
const PALABRAS_EMPRESA = ["Andes", "Horizonte", "Delta", "Cumbre", "Nova", "Altiplano", "Aurora", "Pacífico"];
const SECTORES_EMPRESA = ["Soluciones", "Servicios", "Inversiones", "Comercializadora", "Distribuciones"];
const CIUDADES_CLIENTES = ["Bogotá", "Medellín", "Cali", "Barranquilla", "Bucaramanga", "Cartagena"];
const PESOS_CIUDAD_CLIENTES = [40, 22, 15, 10, 7, 6];

export function generateVentasDataset(seed = 42, numFacturas = 6000, numClientes = 300): VentasDataset {
  const rng = createRng(seed);
  const sucursales: SucursalRow[] = SUCURSALES_DEF.map((s, idx) => ({
    id: idx + 1,
    nombre: s[0],
    ciudad: s[1],
    region: s[2],
    abierta_desde: s[3],
  }));

  const productos: ProductoRow[] = [];
  for (const [categoria, [prefijo, tipo, marcas, modelos, minimo, maximo]] of Object.entries(
    CATALOGO_PRODUCTOS,
  )) {
    for (const marca of marcas) {
      for (const modelo of modelos) {
        const precio = randInt(rng, Math.floor(minimo / 1000), Math.floor(maximo / 1000)) * 1000;
        const id = productos.length + 1;
        productos.push({
          id,
          sku: `${prefijo}-${String(id).padStart(4, "0")}`,
          nombre: `${tipo} ${marca} ${modelo}`,
          categoria,
          marca,
          precio_lista: precio,
        });
      }
    }
  }

  const start = new Date("2025-01-01T00:00:00Z");
  const today = new Date();
  const totalDays = Math.max(30, Math.floor((today.getTime() - start.getTime()) / 86_400_000));
  const dias: string[] = [];
  const pesosDias: number[] = [];
  const temporada: Record<number, number> = { 6: 1.1, 11: 1.3, 12: 1.6 };
  for (let i = 0; i <= totalDays; i++) {
    const d = new Date(start.getTime() + i * 86_400_000);
    const iso = d.toISOString().slice(0, 10);
    dias.push(iso);
    const dayOfWeek = d.getUTCDay();
    const weekend = dayOfWeek === 0 || dayOfWeek === 6 ? 1.3 : 1.0;
    const monthBoost = temporada[d.getUTCMonth() + 1] ?? 1.0;
    pesosDias.push(weekend * monthBoost);
  }

  const clientes: ClienteRow[] = [];
  for (let i = 1; i <= numClientes; i++) {
    const ciudad = weightedChoice(rng, CIUDADES_CLIENTES, PESOS_CIUDAD_CLIENTES);
    const isEmpresa = rng() < 0.14;
    const nombre = isEmpresa
      ? `${choice(rng, SECTORES_EMPRESA)} ${choice(rng, PALABRAS_EMPRESA)} S.A.S.`
      : `${choice(rng, NOMBRES)} ${choice(rng, APELLIDOS)} ${choice(rng, APELLIDOS)}`;
    const documento = isEmpresa
      ? `9${String(randInt(rng, 0, 99_999_999)).padStart(8, "0")}-${randInt(rng, 0, 9)}`
      : String(randInt(rng, 10_000_000, 1_999_999_999));
    const segmento = isEmpresa ? "EMPRESA" : "PERSONA";
    const email = rng() < 0.9 ? `cliente${String(i).padStart(5, "0")}@example.com` : null;
    clientes.push({
      id: i,
      nombre,
      documento,
      email,
      segmento,
      ciudad,
      creado_en: "2024-06-15",
    });
  }

  const fechas: string[] = [];
  for (let i = 0; i < numFacturas; i++) {
    fechas.push(weightedChoice(rng, dias, pesosDias));
  }
  fechas.sort();

  const pesosSucursal = SUCURSALES_DEF.map((s) => s[4]);
  const facturas: FacturaRow[] = [];
  const factura_detalle: FacturaDetalleRow[] = [];
  const diariasMap = new Map<string, VentaDiariaRow>();
  const mensualesMap = new Map<string, VentaMensualRow>();
  const currentMonthPrefix = today.toISOString().slice(0, 7);

  for (let fId = 1; fId <= numFacturas; fId++) {
    const fecha = fechas[fId - 1]!;
    const cliente_id = fId <= numClientes ? fId : randInt(rng, 1, numClientes);
    const sucursal_id = weightedChoice(
      rng,
      [1, 2, 3, 4, 5, 6],
      pesosSucursal,
    );
    const canal = weightedChoice(rng, CANALES, PESOS_CANAL);
    const estado = weightedChoice(rng, ESTADOS, PESOS_ESTADO);

    const numLineas = weightedChoice(rng, [1, 2, 3, 4], [45, 30, 15, 10]);
    let sumaLineas = 0;
    let unidades = 0;
    const usedProds = new Set<number>();
    for (let l = 0; l < numLineas; l++) {
      let prod = choice(rng, productos);
      while (usedProds.has(prod.id)) prod = choice(rng, productos);
      usedProds.add(prod.id);

      const cantidad =
        canal === "MAYORISTA"
          ? randInt(rng, 5, 25)
          : weightedChoice(rng, [1, 2, 3], [75, 18, 7]);
      const precio_unitario = prod.precio_lista;
      const total_linea = cantidad * precio_unitario;
      factura_detalle.push({
        id: factura_detalle.length + 1,
        factura_id: fId,
        producto_id: prod.id,
        cantidad,
        precio_unitario,
        total_linea,
      });
      sumaLineas += total_linea;
      unidades += cantidad;
    }

    let pct = weightedChoice(rng, [0, 5, 10], [70, 20, 10]);
    if (canal === "MAYORISTA") pct += 5;
    const descuento = Math.floor((sumaLineas * pct) / 100);
    const subtotal = sumaLineas - descuento;
    const impuesto = Math.floor((subtotal * 19) / 100);
    const total = subtotal + impuesto;

    facturas.push({
      id: fId,
      numero: `FV-${String(fId).padStart(7, "0")}`,
      fecha,
      cliente_id,
      sucursal_id,
      canal,
      subtotal,
      descuento,
      impuesto,
      total,
      estado,
    });

    if (estado === "PAGADA") {
      const dKey = `${fecha}|${sucursal_id}|${canal}`;
      const dEntry = diariasMap.get(dKey);
      if (dEntry) {
        dEntry.total_ventas += total;
        dEntry.num_facturas += 1;
        dEntry.unidades += unidades;
      } else {
        diariasMap.set(dKey, {
          fecha,
          sucursal_id,
          canal,
          total_ventas: total,
          num_facturas: 1,
          unidades,
        });
      }

      const mesPrefix = fecha.slice(0, 7);
      if (mesPrefix !== currentMonthPrefix) {
        const mes = `${mesPrefix}-01`;
        const mKey = `${mes}|${sucursal_id}`;
        const mEntry = mensualesMap.get(mKey);
        if (mEntry) {
          mEntry.total_ventas += total;
          mEntry.num_facturas += 1;
          mEntry.unidades += unidades;
        } else {
          mensualesMap.set(mKey, {
            mes,
            sucursal_id,
            total_ventas: total,
            num_facturas: 1,
            unidades,
          });
        }
      }
    }
  }

  return {
    sucursales,
    productos,
    clientes,
    facturas,
    factura_detalle,
    ventas_diarias: [...diariasMap.values()],
    ventas_mensuales: [...mensualesMap.values()],
  };
}

export function loadDefaultVentasModel(): SemanticModel {
  const modelPath = path.resolve("examples/ventas/semantic-model.yaml");
  const raw = fs.readFileSync(modelPath, "utf-8");
  const parsed = yaml.load(raw) as SemanticModel;
  return { ...parsed, dialect: "sqlite" };
}
