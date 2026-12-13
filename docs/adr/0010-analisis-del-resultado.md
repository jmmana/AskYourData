# ADR 0010 · El análisis del resultado es una segunda llamada, con hechos calculados en código

- **Estado:** aceptada
- **Fecha:** 2026-12-13

## Contexto

La [épica #244](https://github.com/jmmana/AskYourData/issues/244) agrega al turno un **análisis** breve debajo de la respuesta («subió 12 % frente a octubre; Bogotá aportó la mitad»). Es la parte con más riesgo de la épica: puede inventar cifras, filtrar filas que el nivel de privacidad no permite enviar y obliga a un evento nuevo que tres SDKs deben tolerar.

## Decisión

### 1. Cómo se produce

1. El motor calcula **hechos deterministas** del resultado en código (variación contra el período anterior, top N, tendencia, picos). El modelo no calcula nada.
2. Después de `answer`, el orquestador hace **una segunda llamada** a la pasarela con la tarea `analysis`. Recibe la pregunta, los hechos y, solo si el nivel lo permite, las filas.
3. Cada cifra del texto se comprueba contra los hechos, igual que en `answer`. Si falla la comprobación, o la llamada falla, se usa una **plantilla de respaldo** que verbaliza los hechos sin modelo.
4. El análisis nunca bloquea el turno: la respuesta, la tabla y el gráfico ya se entregaron. Si el análisis falla, el turno termina bien y el análisis se omite o muestra la plantilla.

### 2. Qué se envía al proveedor

La tarea `analysis` pasa por el interceptor `backend/app/llm/privacy.py` como cualquier otra y **no puede exceder el nivel de la fuente**.

| Nivel | Qué recibe `analysis` | Resultado |
|---|---|---|
| `schema` | Nada de datos: ni filas ni hechos con valores. No se hace la llamada | Solo la plantilla de respaldo, armada en local |
| `aggregates` *(por defecto)* | Los hechos calculados y, si el resultado tiene ≤ 50 filas, las filas | Redactado por el modelo |
| `samples` | Lo mismo que `aggregates` | Redactado por el modelo |

Las columnas ocultas nunca salen, en ningún nivel. Con más de 50 filas se envían solo los hechos agregados. `analysis` se agrega a las tareas que el interceptor revisa (`planner`, `sql`, `answer`, `suggest`) y registra categorías y contenido enviado igual que ellas.

### 3. Qué se persiste

El turno guarda en sus eventos el texto final del análisis (evento `analysis`) y los hechos con los que se comprobó, para reconstruir la conversación sin llamar de nuevo al modelo. Los fragmentos `analysis.delta` **no** se persisten. Los hechos no incluyen columnas ocultas ni más filas de las que el resultado ya guarda. Persistir el análisis no cambia la retención ni el borrado del turno.

### 4. Contrato del evento

| Evento | Datos | La interfaz… |
|---|---|---|
| `analysis.delta` | `{text}` | Escribe el análisis en vivo |
| `analysis` | `{text, source: llm · template}` | Texto final; `source` indica si lo redactó el modelo o la plantilla |

Orden: `answer` → `analysis.delta`* → `analysis` → `turn.completed`. Un turno sin análisis (nivel `schema` sin plantilla aplicable, resultado vacío, fallo) simplemente no emite estos eventos.

**Compatibilidad con los SDKs.** Agregar eventos es un cambio compatible hacia atrás si los clientes toleran tipos desconocidos. Python los envía a `UnknownEvent` y TypeScript los ignora por tipo; **.NET** resuelve el tipo con un `switch` explícito y debe agregar los dos casos y definir qué hace con los desconocidos antes de que el backend los emita. Se actualizan `docs/FLUJO_CONVERSACIONAL.md`, `docs/API.md`, OpenAPI y los tres SDKs en la tarea #252, y el backend no emite el evento hasta que esa tarea esté lista. Antes de v1.0.0 se anuncia en el `CHANGELOG`.

## Consecuencias

- ✅ Las cifras del análisis salen del código y se comprueban; el modelo solo redacta.
- ✅ Misma garantía de privacidad que el resto de tareas, con un único interceptor.
- ✅ La respuesta no espera al análisis: la latencia percibida no empeora.
- ⚠️ Segunda llamada al proveedor: más costo y tokens por turno (se suman a `usage`).
- ⚠️ En `schema` el análisis es una plantilla, menos rico.
- ⚠️ Los SDKs viejos deben tolerar eventos desconocidos; .NET requiere cambio previo.

## Alternativas consideradas

- **Pedir respuesta y análisis en una sola llamada.** Ahorra una llamada, pero ata el análisis a la latencia de la respuesta, mezcla dos comprobaciones de cifras y un fallo del análisis rompe la respuesta.
- **Que el modelo calcule las comparaciones.** Los modelos se equivocan en aritmética; es justo la alucinación que se quiere evitar.
- **Análisis solo con plantillas.** Seguro y barato, pero rígido; se conserva como respaldo y como único modo en `schema`.
- **Enviar siempre todas las filas.** Viola el nivel `aggregates` (≤ 50 filas) y el costo crece sin límite.
- **Reutilizar `answer` / `answer.delta` para el análisis.** Obliga a los clientes a distinguirlos por contenido y rompe el significado actual del evento.
