# ADR 0009 · Diagramas, notas y comentarios del modelo

- **Estado:** aceptada
- **Fecha:** 2026-12-09

## Contexto

Queremos que las personas vean el modelo de una fuente como diagrama, le agreguen contexto para la IA y conversen sobre él. Hay que decidir qué se guarda y qué sigue viniendo del modelo semántico.

## Decisión

1. **Una fuente, varios diagramas.** Cada diagrama pertenece a una sola fuente; nunca mezcla tablas de dos.
2. **El diagrama es solo una vista.** Guarda los nombres de las tablas que muestra y su disposición (`positions` y `view`). Tablas, columnas y relaciones salen siempre del modelo vigente; no hay copia.
3. **Nota y comentario son cosas distintas.** La **nota** es contexto para la IA, va pegada a una tabla, columna o relación y es de la fuente (la comparten todos sus diagramas). El **comentario** es conversación entre personas (hilo con respuestas y estado resuelto/abierto) y no llega a la IA.
4. **Destinos.** `target_kind` (`table`, `column`, `relationship`) y `target_ref` (`tabla`, `tabla.columna`, `origen.col->destino.col`). Se validan contra el modelo vigente al crear; si el modelo cambia después, la nota queda guardada aunque el destino ya no exista.
5. **Permisos.** Toda ruta exige sesión y acceso a la fuente. Crear, editar y borrar notas exige ser editor del modelo, que hoy es administrador (lo mismo que publicar el modelo). Comentar basta con tener acceso. Un diagrama lo cambia su autor o un administrador.
6. **Tablas ocultas.** Se aplica el rol del usuario (`hidden_tables`): no se devuelven notas ni comentarios cuyo destino toque una tabla oculta, y esas tablas se quitan de los diagramas. Se responde como si no existieran.
7. **Texto.** Notas y comentarios se guardan tal cual, con límite de 2000 caracteres. La defensa contra inyección de prompt está al armar el prompt: la nota viaja como una descripción más, marcada como dato no confiable y sin poder cerrar su bloque.
8. **Cómo llega a la IA.** La nota se suma a la descripción de su tabla o columna; la de una relación, a la columna de origen, y solo si el rol ve las dos puntas. El modelo publicado no cambia (`app/semantic/notes.py`).

## Consecuencias

- ✅ Borrar un diagrama no pierde notas ni comentarios.
- ✅ El modelo semántico sigue siendo la única fuente de verdad de la estructura.
- ⚠️ Una nota cuyo destino desaparece del modelo queda huérfana y se ignora.
- ⚠️ Cuando exista un rol de editor distinto del administrador, habrá que cambiar la dependencia `EDITOR` en `app/api/diagrams.py`.
