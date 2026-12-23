# ADR 0011 · Demo ampliada: generador con semilla, sin red y activada por el usuario

- **Estado:** aceptada
- **Fecha:** 2026-12-13

## Contexto

La [épica #261](https://github.com/jmmana/AskYourData/issues/261) quiere que cualquiera pruebe AskYourData en un minuto con una base de ejemplo rica, sin conectar la suya. Hoy `backend/app/demo/seed.py` genera el dataset «Ventas» (7 tablas) y la imagen lo crea siempre al arrancar ([ADR 0008](0008-imagen-unica-con-sqlite.md)). Hace falta un dataset mayor (comercio omnicanal, de 16 a 18 tablas con jerarquías de más de 3 niveles) y decidir cómo se produce, dónde vive y quién lo activa.

## Decisión

1. **Generador determinista con semilla.** La demo se genera con `app.demo.seed`, que se extiende al esquema nuevo. No usa red, API pública ni descargas.
2. **Ningún `.db` en git.** Solo el código y el esquema versionados; la base se genera al activarla.
3. **Tema: comercio omnicanal.** Tiendas, canales en línea, catálogo con categorías jerárquicas, clientes, pedidos, pagos, envíos, devoluciones e inventario, de 16 a 18 tablas relacionadas.
4. **La activa el usuario por elección explícita.** En el primer uso se pregunta «¿Cargar datos de ejemplo?» con el tamaño estimado y el aviso de que no usa internet. Nada se crea sin esa elección.
5. **Datos ficticios.** Nombres inventados y correos con el dominio reservado `example.com`; sin datos reales ni derivados de ellos.
6. **Dónde vive.** En la imagen Docker y el despliegue. Los SDKs (PyPI, npm, NuGet) son solo clientes y no incluyen la demo.

### Convenciones

| Aspecto | Convención |
|---|---|
| Moneda | Pesos colombianos (COP) en enteros, sin decimales, como el dataset «Ventas» actual |
| Idioma | Español: nombres de tablas, columnas y datos |
| Fechas | Ventana fija que termina en `--hasta` (por defecto, la fecha de generación); las fechas son `DATE` ISO 8601 |
| Reproducibilidad | `--seed` (por defecto 42) y `--hasta` determinan los datos: mismos valores, mismos bytes lógicos. Las evaluaciones fijan ambos |
| Privacidad | Correos `@example.com`; teléfonos y documentos inventados con formatos no reales |

## Consecuencias

- ✅ Reproducible: las evaluaciones grabadas y las pruebas dan los mismos resultados.
- ✅ Funciona sin internet y sin depender de terceros ni de sus licencias.
- ✅ El repositorio no crece con binarios y el esquema se revisa como código.
- ✅ El usuario decide qué hay en su instancia; la app no mezcla datos de ejemplo con los suyos sin avisar.
- ⚠️ Generar tarda unos segundos y ocupa disco; por eso se muestra el tamaño estimado.
- ⚠️ Los datos sintéticos no reflejan toda la irregularidad de los reales.
- ⚠️ La imagen ya no crea la demo siempre: cambia el arranque (tarea #267).

## Alternativas consideradas

- **API pública en vivo.** Depende de internet y de su disponibilidad, no es reproducible, complica las evaluaciones y obliga a revisar licencias y datos personales.
- **Archivo `.db` en el repositorio.** Binario que no se revisa en un PR, crece con cada cambio, esconde el esquema y no admite `--seed` ni `--hasta`.
- **Crear la demo siempre al arrancar.** Es el comportamiento actual; mezcla datos de ejemplo con los del usuario y gasta tiempo y disco aunque no se use.
- **Incluir la demo en los SDKs.** Los SDKs son clientes; llevar datos allí duplicaría el dataset en tres paquetes.
- **Paquete opcional de datos reales.** Fuera de alcance por ahora.

## Actualización (2026-12-23)

El dataset pasa de 18 a 26 tablas: compras, envíos, posventa y gastos, para poder hacer preguntas que cruzan más áreas. Lo demás de esta decisión sigue igual.
