# ADR 0012 · Quién puede ver el SQL se decide por rol y lo impone el backend

- **Estado:** aceptada
- **Fecha:** 2026-12-13

## Contexto

El chat muestra el SQL de cada respuesta en un modal. Hoy solo existe `showSql` en el chat embebido ([#255](https://github.com/jmmana/AskYourData/issues/255)), que es una opción de interfaz de la página anfitriona: ocultar el icono no impide leer el evento `sql` en la red, en el historial de la conversación ni en la respuesta de `POST /chat`. Para una organización que no quiere exponer nombres de tablas o columnas a un rol, eso no es una protección ([#259](https://github.com/jmmana/AskYourData/issues/259)).

## Decisión

1. **El permiso se declara por rol del modelo semántico**: `security.roles[].can_view_sql` (booleano, **por defecto `true`**). No se crea un permiso aparte de los roles de administración: el rol del modelo ya es la identidad con la que se consulta, también para usuarios finales de una API key o de un token de sesión.
2. **Lo impone el backend.** Si el rol del turno tiene `can_view_sql: false`, el orquestador no emite el evento `sql` ni lo guarda: no sale por `POST /chat/stream`, ni por `POST /chat` (que no incluye `sql`), ni por el historial de conversaciones.
3. **La auditoría no cambia**: `QueryRun.sql_final` sigue guardando el SQL, y solo lo ve quien administra.
4. **`showSql` sigue siendo solo presentación** (por ejemplo, para quien sí tiene permiso pero la página no quiere el modal). Nunca se documenta como seguridad.
5. El resultado y la respuesta no cambian: el rol sigue viendo los datos a los que el guardián le da acceso.

## Consecuencias

- Cambio aditivo: los modelos existentes se comportan igual (`true`). El esquema JSON del modelo (`docs/schema/semantic-model.schema.json`) gana un campo opcional; la API HTTP no cambia de forma.
- Un rol sin permiso no ve en la interfaz el icono «SQL» porque nunca llega el evento (el chat ya lo oculta si no hay `sql`).
- Quien el modelo no declara (sin rol) conserva el permiso.
- Una conversación guardada antes del cambio conserva sus eventos `sql`: el permiso se evalúa al producir el turno, no al leerlo.
- Pendiente: editar el campo desde la pestaña Seguridad del modelo (hoy se escribe en el YAML).

## Alternativas descartadas

- **Solo ocultar en el frontend:** no es seguridad; el SQL sigue en la red.
- **Permiso por usuario administrador / `viewer`:** el rol de administración no participa en las consultas de usuarios finales; el rol del modelo sí.
- **Quitar el SQL también de la auditoría:** la auditoría es para quien administra y necesita el SQL final para revisar.
