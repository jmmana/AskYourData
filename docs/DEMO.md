# Guía de la demo

AskYourData trae dos bases de ejemplo, con datos **ficticios** generados en tu servidor con una semilla fija. No usan internet ni hay archivos `.db` en git ([ADR 0011](adr/0011-demo-ampliada-con-semilla.md)).

| Id | Fuente que crea | Tablas | Para qué sirve |
|---|---|---|---|
| `ventas` | Ventas (demo) | 7 | Probar rápido: sucursales, productos y facturas |
| `omnicanal` | Comercio omnicanal (demo) | 18 | Probar con jerarquías de más de 3 niveles, pagos, devoluciones e inventario. Esquema y diagrama: [DEMO_OMNICANAL.md](DEMO_OMNICANAL.md) |

Cada una crea una fuente de datos SQLite de solo lectura, con su modelo semántico publicado (versión 1) y sus roles: [`examples/ventas/`](../examples/ventas/semantic-model.yaml) y [`examples/omnicanal/`](../examples/omnicanal/semantic-model.yaml).

## Qué ve la persona administradora la primera vez

La instalación vacía **no crea ninguna demo**. Si inicias sesión como administrador y no hay fuentes de datos, el chat muestra la pantalla **«¿Cargar datos de ejemplo?»**: una tarjeta por demo con sus tablas, el tamaño y la duración aproximados (unos 8-9 MB y unos 5 s) y el aviso de que no usa internet. Pulsa **Cargar «…»**: al terminar, el chat se abre sobre esa fuente. También puedes elegir **Conectar mi propia base**.

Para responder necesitas un proveedor de IA: añádelo en **Proveedores** (o usa Ollama local, ver el [README](../README.md#try-it-in-60-seconds)). Preguntas para empezar: *«¿Cuánto vendí?»* (la respuesta trae análisis, tabla descargable, gráfico y el SQL en un modal).

## Cargar una demo

Tres caminos equivalentes; todos son idempotentes (si ya está cargada no se duplica).

1. **Desde la interfaz:** la pantalla de primer uso de arriba.
2. **Desde la API** (sesión de administrador; ver [API.md](API.md#demos-de-ejemplo)):

   ```bash
   curl -s -H "Authorization: Bearer $TOKEN" http://localhost:8080/api/v1/demos          # catálogo y estado
   curl -s -X POST -H "Authorization: Bearer $TOKEN" http://localhost:8080/api/v1/demos/omnicanal
   ```

   `201` si la creó, `200` si ya estaba cargada, `404` (`demo_not_found`) si el id no existe.
3. **Al arrancar**, para despliegues sin intervención, con la variable `ASKYOURDATA_DEMO` en `.env` o en el entorno del contenedor:

   | Valor | Efecto |
   |---|---|
   | vacío, sin definir o `false` | No se crea nada (el valor por defecto) |
   | `true` o `ventas` | Carga «Ventas (demo)» |
   | `omnicanal` | Carga «Comercio omnicanal (demo)» |

   Solo actúa si todavía no hay ninguna fuente de datos.

La base se genera en `/data/demo/` (o en `$ASKYOURDATA_DATA_DIR/demo/`) la primera vez y se reutiliza después. Fuera de la imagen, por ejemplo con `uv run uvicorn` desde `backend/`, `/data` no existe y se usa `./data/demo/` (ignorado por git).

## Regenerar con otra semilla

La carga desde la interfaz, la API y `ASKYOURDATA_DEMO` usan siempre la semilla 42. Para otra semilla o fecha de corte, genera el archivo con el CLI (el mismo `--seed` y `--hasta` dan el mismo archivo byte a byte):

```bash
cd backend
uv run python -m app.demo.seed --dataset omnicanal --out demo/omnicanal.db --seed 7 --hasta 2026-12-01
```

Sin `--dataset` (o con `--dataset ventas`) se genera «Ventas». El archivo resultante es una base SQLite normal: conéctala como una fuente de datos propia (y arma su modelo semántico con el de `examples/` como punto de partida). Detalles del generador y de las filas por tabla: [DEMO_OMNICANAL.md](DEMO_OMNICANAL.md#generador-con-semilla).

## Apagar o quitar la demo

- **Que no se cargue al arrancar:** deja `ASKYOURDATA_DEMO` vacío o en `false`.
- **Quitar la fuente:** elimínala en **Fuentes de datos** (o con `DELETE /api/v1/datasources/{id}`). El archivo de `/data/demo/` se conserva y se reutiliza si la vuelves a cargar; bórralo si quieres regenerarlo.

## Los SDKs no incluyen la demo

Los SDKs de Python (PyPI), TypeScript (npm) y .NET (NuGet) son solo clientes de la API: **no traen datos ni el generador**. La demo vive en la imagen Docker y en el despliegue del servidor. Con un SDK puedes listar y cargar demos contra tu servidor (`/api/v1/demos`), pero la base siempre se genera en el servidor.
