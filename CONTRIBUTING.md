# Contribuir a AskYourData

¡Gracias por tu interés! AskYourData está en **desarrollo activo**: la [v1.4.1](https://github.com/jmmana/AskYourData/releases/tag/v1.4.1) ya está publicada, la documentación y el backlog son públicos y cada tarea es un issue. Las contribuciones más valiosas hoy son **opinar sobre el diseño**, probar la app y los SDKs, y trabajar los issues abiertos.

*English speakers: issues and PRs in English are welcome. The docs and backlog are in Spanish, the project's primary language.*

## Formas de contribuir

| Quieres… | Haz esto |
|---|---|
| Opinar sobre una decisión | Comenta en la épica o tarea correspondiente, o abre un issue con la plantilla **Idea** |
| Reportar un error en la documentación | Abre un issue **Error** o envía un PR directo |
| Proponer una funcionalidad | Plantilla **Idea**: el problema primero, la solución después |
| Desarrollar una tarea | Elige un issue con `tipo:tarea` sin asignar, comenta que lo tomas y sigue el flujo de abajo |

## Cómo se escribe una tarea

Cada tarea del backlog sigue el mismo formato, pensado para que **cualquier persona o agente que no conoce el repo** sepa qué hacer, dónde y cómo comprobar que terminó:

| Sección | Qué contiene |
|---|---|
| **Objetivo** | Un solo resultado y su motivo |
| **Criterios de aceptación** | Casillas `- [ ]`, cada una verificable con un comando o una prueba |
| **Archivos relevantes** | Dónde se trabaja y qué pruebas deben seguir pasando |
| **Tamaño** | S (hasta medio día), M (1 a 2 días), L (3 a 5 días). Si no cabe en L, se divide |
| **Notas** | Épica, dependencias (`Depende de #N`) y documentación de referencia |

Las épicas agrupan tareas como *sub-issues* y las dependencias se registran como relaciones *blocked by* de GitHub, así el orden de trabajo es explícito.

## Etiquetas

| Grupo | Etiquetas |
|---|---|
| Tipo | `tipo:épica`, `tipo:tarea`, `tipo:spike`, `tipo:bug`, `tipo:idea` |
| Área | `área:backend`, `área:frontend`, `área:ia`, `área:datos`, `área:seguridad`, `área:infra`, `área:calidad`, `área:docs` |
| Prioridad | `p0` (bloquea el hito), `p1` (necesaria para el hito), `p2` (mejora) |
| Tamaño | `size:s`, `size:m`, `size:l` |

## Flujo de trabajo

1. Rama desde `main`: `tarea/<número>-<descripción-corta>` (por ejemplo `tarea/42-resolutor-periodos`).
2. Commits pequeños en español, en imperativo y explicando el porqué: `Agregar el resolutor de «últimos N días»`.
3. Pruebas y verificaciones locales en verde (`make check` cuando exista el código).
4. PR con la plantilla, enlazando el issue (`Cierra #42`) y marcando los criterios cumplidos.
5. Una revisión aprobada y CI en verde para fusionar.

## Archivos pequeños

Un archivo de código tiene **300 líneas como máximo**, pruebas incluidas, y conviene que una función no pase de 50.

- Si algo se pasa, se divide **por propósito**, en archivos con nombre de lo que hacen (`turn_period.py`, `useEdgeRouting.ts`), nunca numerados. Dividir es mover: la lógica no cambia en el mismo commit.
- Los que ya se pasaban están en [`tools/file-size/baseline.json`](tools/file-size/baseline.json) y **solo pueden encoger**. Si vas a agregar algo a uno de ellos, primero sácale una parte.
- `backend/tests/test_file_size.py` lo comprueba en cada PR. Para verlo sin correr las pruebas: `python tools/file-size/check.py`. Al encoger uno, actualiza la lista con `--update-baseline`, que nunca sube ni agrega.
- Lo generado no cuenta.

## Definición de terminado

- Todos los criterios de aceptación del issue están marcados y son verificables.
- Pruebas nuevas para el comportamiento nuevo; las existentes siguen pasando.
- Lint y tipos sin errores.
- Si cambia un contrato (API, modelo semántico, eventos SSE, configuración), la documentación en `docs/` se actualiza en el mismo PR.
- Sin secretos, credenciales ni datos reales en el código, las pruebas o los logs.

## Versionado de la API

Política completa: [docs/INTEGRACION.md](docs/INTEGRACION.md#versionado-de-la-api).

- Todo vive bajo `/api/v1`. La especificación se sirve en `/api/v1/openapi.json` y se guarda en [`docs/openapi/v1.json`](docs/openapi/v1.json). Si tu cambio toca la API, regénerala con `uv run python -m app.api.openapi` (desde `backend/`); CI falla si difiere de la app.
- Antes de **v1.0.0** el contrato puede cambiar, pero cada cambio incompatible se anuncia en el `CHANGELOG`.
- Desde v1.0.0 un cambio incompatible solo llega en `/api/v2`.
- CI compara la especificación del PR con la de `main` y falla ante un cambio incompatible, salvo que el PR tenga la etiqueta `api:cambio-incompatible` **y** una entrada en el `CHANGELOG`.
- Para retirar un endpoint, márcalo con `deprecated_route(sunset=...)` de `app/api/deprecation.py`: agrega las cabeceras `Deprecation` y `Sunset` y lo marca como obsoleto en OpenAPI. Debe haber al menos 6 meses entre el aviso y el retiro.

## Decisiones de diseño

Si tu propuesta cambia una decisión registrada en [`docs/adr/`](docs/adr/), escribe un ADR nuevo que la reemplace y explica por qué. Las decisiones aceptadas no se editan.

## Conducta

Se espera trato respetuoso y constructivo. Critica ideas, no personas.
