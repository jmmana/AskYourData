# API

> Borrador del contrato. FastAPI genera la especificación OpenAPI completa en `/api/v1/docs` cuando el backend exista; este documento fija los recursos y el streaming para que backend y frontend avancen en paralelo.

Convenciones: JSON, prefijo `/api/v1`, identificadores UUID, errores con forma `{"error": {"code": "…", "message": "…", "details": {…}}}`. Política de versiones: [INTEGRACION.md](INTEGRACION.md#versionado-de-la-api).

## Autenticación

Todas las rutas salvo `/api/v1/health` y `/api/v1/auth/*` exigen `Authorization: Bearer <credencial>` desde el hito M3 (antes, modo desarrollo sin login). Tres tipos de credencial:

| Credencial | Quién la usa | Qué puede |
|---|---|---|
| JWT de usuario | La interfaz de AskYourData, tras el login | Lo que permita el usuario (administrador o no) |
| API key `ayd_…` | El backend de una app que integra AskYourData | Lo que permitan sus alcances, fuentes y roles; declara el usuario final en `user` |
| Token de sesión | El chat embebido en el navegador | Solo chat, en una fuente, como un usuario, desde un origen, por 15 minutos |

Detalle y ejemplos: [INTEGRACION.md](INTEGRACION.md).

### Sesión de usuario (JWT)

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/v1/auth/login` | `{email, password, code?}` → `{access_token, token_type, expires_in, user}`. Si la cuenta usa dos pasos y falta `code`: **401** `two_factor_required`; si no es correcto o ya se usó: **401** `invalid_code`. El refresh token se entrega en la cookie `HttpOnly` `askyourdata_refresh` (`SameSite=Strict`, ruta `/api/v1/auth`, 7 días) |
| `POST` | `/api/v1/auth/refresh` | Con la cookie, emite un nuevo JWT y rota la cookie |
| `POST` | `/api/v1/auth/logout` | Borra la cookie y anula los tokens de esta sesión, incluido el JWT vigente; las sesiones del usuario en otros dispositivos siguen abiertas |
| `GET` | `/api/v1/auth/me` | Usuario autenticado |
| `POST` | `/api/v1/auth/password` | Cambia la contraseña propia: `{current_password, new_password}` (8 o más caracteres). Cierra las demás sesiones y responde como el login. **403** `wrong_password` si la actual no es correcta; cuenta como intento de entrada |
| `GET` | `/api/v1/auth/password/forgot` | `{enabled}`: si se puede [recuperar la contraseña](SEGURIDAD.md#recuperar-la-contraseña) por correo. Pública |
| `POST` | `/api/v1/auth/password/forgot` | `{email}` → 202, exista o no la cuenta. **409** `mail_not_configured`. Pública |
| `POST` | `/api/v1/auth/password/reset` | `{token, new_password}` → 204 y cierra las sesiones. **400** `invalid_reset_token` si el enlace venció o ya se usó. Pública |
| `GET` | `/api/v1/auth/two-factor` | [Verificación en dos pasos](SEGURIDAD.md#verificación-en-dos-pasos) propia: `{enabled, recovery_codes_left}` |
| `POST` | `/api/v1/auth/two-factor/start` | `{password}` → `{secret, uri}` para la app autenticadora. Aún no activa nada |
| `POST` | `/api/v1/auth/two-factor/enable` | `{code}` → `{recovery_codes}`, que se muestran una sola vez. **403** `invalid_code` |
| `POST` | `/api/v1/auth/two-factor/disable` | `{password, code}`: quita los dos pasos propios |
| `GET` | `/api/v1/auth/oidc` | Otras formas de entrar configuradas: `[{id, name}]`. Pública |
| `GET` | `/api/v1/auth/oidc/{id}/start` | Lleva el navegador a la página del proveedor |
| `GET` | `/api/v1/auth/oidc/{id}/callback` | Vuelta del proveedor: deja la cookie de sesión y lleva a `/`; si falla, a `/login?sso_error=…` ([detalle](SEGURIDAD.md#entrar-con-google-o-microsoft)) |

- El JWT (HS256, firmado con `ASKYOURDATA_SECRET_KEY`) dura 15 minutos; la interfaz lo guarda solo en memoria.
- Las rutas de administración exigen `is_admin` (403 `forbidden` si no); sin credencial válida, 401.
- 5 intentos fallidos por correo en 15 minutos bloquean el correo durante el resto de la ventana (429 `too_many_attempts`). El contador vive en la base de la app, así que vale igual con varias réplicas.
- Primer arranque: si no hay ningún administrador y existen `ASKYOURDATA_ADMIN_EMAIL` y `ASKYOURDATA_ADMIN_PASSWORD`, se crea ese administrador.
- `ASKYOURDATA_COOKIE_SECURE` (por defecto `true`) controla el atributo `Secure` de la cookie; ponla en `false` solo en desarrollo sin HTTPS.

## Salud

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/health` | Estado, versión y conectividad con la BD de la app |

## Fuentes de datos

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/datasources` | Lista (URL siempre enmascarada). Sin ser administrador, solo las fuentes con permiso y con `url` en `***` |
| `POST` | `/api/v1/datasources` | Conecta una base. **Basta `url`**: `dialect` sale del motor de la URL (`postgresql`/`postgres` → `postgres`, `mysql`/`mariadb` → `mysql`, `mssql` → `tsql`, `oracle`, `snowflake`, `bigquery`, `sqlite`, con o sin `+driver`; otro motor: 422 `unknown_url_scheme` con la lista de los soportados) y `name`, del nombre de la base en la URL (en SQLite, el archivo sin extensión; si ya existe, `nombre (2)`). `postgres://` se guarda como `postgresql://`. Opcionales: `name`, `dialect`, `execute`, `max_rows`, `timeout_seconds`, `privacy`, `analysis` (interruptor del análisis tras la respuesta, apagado por defecto; ADR 0010). Al crearla lee el esquema y publica la versión 1 del modelo semántico ([modelo automático](MODELO_SEMANTICO.md#modelo-automático-al-conectar)): la respuesta trae `model_ready` y, si no se pudo, `model_error` («No se pudo leer el esquema de la base: …», sin URL ni credenciales). La fuente se crea aunque la base no responda |
| `PATCH` | `/api/v1/datasources/{id}` | Actualiza; `url` solo se reemplaza si se envía (`postgres://` se guarda como `postgresql://`) |
| `DELETE` | `/api/v1/datasources/{id}` | Elimina (409 `managed_by_config` si `managed_by = config`; igual en `PATCH`) |
| `POST` | `/api/v1/datasources/{id}/test` | Prueba la conexión: `{ok, latency_ms, server_version, error?}`; `error` es `{kind, message}` con `kind` en `auth`, `network`, `driver_missing` o `unknown` (si falta el driver, el mensaje indica el extra: `uv sync --extra sqlserver`). Guarda el resultado en la fuente: `GET /datasources` devuelve `last_test_ok`, `last_test_at` y `last_test_error_kind` (`null` si nunca se probó); solo se guarda el tipo de error, nunca la URL ni el mensaje |

Ver la lista exige sesión; crear, cambiar, borrar y probar la conexión exigen administrador (403 `forbidden` si no).

## Demos de ejemplo

La instalación vacía **no crea ninguna demo** ([ADR 0011](adr/0011-demo-ampliada-con-semilla.md)): la persona administradora elige. Ambas rutas exigen sesión de administrador (`403` si no). La base se genera en el servidor con semilla fija; **no usa internet**.

- `GET /api/v1/demos` → `[{id, name, description, tables, approx_size_mb, approx_seconds, uses_internet, status, datasource_id}]`. `id` es `ventas` (7 tablas) u `omnicanal` (26 tablas). `status` es `available` o `loaded` (`datasource_id` solo si está cargada). El tamaño y el tiempo son aproximados, para mostrarlos antes de confirmar.
- `POST /api/v1/demos/{id}` (sin cuerpo) genera la base, crea la fuente de datos y publica la versión 1 de su modelo semántico. **Idempotente**: `201` si la creó, `200` si ya estaba cargada (misma respuesta, mismo `datasource_id`); `404` con `error.code = demo_not_found` si el id no existe. Tarda unos segundos y la respuesta llega al terminar.

Para despliegues automáticos, `ASKYOURDATA_DEMO=true` (o `ventas`) carga «Ventas» al arrancar y `ASKYOURDATA_DEMO=omnicanal` carga «Comercio omnicanal», solo si no hay otras fuentes. Sin definir, vacía o `false`, no se crea nada (antes se creaba «Ventas» por defecto).

## Métricas sugeridas

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/datasources/{id}/metrics` | Métricas que el rol del usuario puede consultar, para sugerir preguntas. Basta con sesión (no exige administrador) |

Responde `{metrics: [{name, label, description, requires_period, default_period, dimensions}]}`. Solo incluye las métricas cuya tabla no está oculta para el rol del usuario (el rol de su permiso; para administradores sin permiso, el rol por defecto del modelo). `dimensions` son nombres para mostrar (primer sinónimo de la columna o su nombre legible), sin las de tablas o columnas ocultas. No trae SQL, expresiones, filtros, tablas ni columnas físicas. Una fuente inexistente, sin modelo o sin permiso para el usuario responde la misma `404 datasource_not_found`.

## Modelo semántico

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/datasources/{id}/semantic` | Versión vigente del modelo |
| `PUT` | `/api/v1/datasources/{id}/semantic` | Publica una versión nueva (solo administradores). Cuerpo `{base_version, model}`; `base_version` es la versión vigente que vio el cliente (`0` si no hay ninguna). Valida antes de guardar: 422 con `error.details.errors = [{path, message}]` y sin guardar; 409 `version_conflict` (con `details.current_version`) si alguien publicó antes. Para volver a una versión anterior, se publica su modelo como versión nueva |
| `PATCH` | `/api/v1/datasources/{id}/semantic/annotations` | Cambia las notas de una tabla (solo administradores) y publica una versión nueva. Cuerpo `{table, description?, color?, column_descriptions?}`: lo que no viene no cambia; `null` o vacío borra. Si nada cambia, devuelve la versión vigente sin crear otra. 404 `table_not_found`; 422 `unknown_columns` |
| `GET` | `/api/v1/datasources/{id}/semantic/versions` | Historial (`version`, `created_by`, `created_at`, `auto_generated`), la más reciente primero. `auto_generated` es `true` en la versión que se generó sola desde el esquema al conectar la base |
| `POST` | `/api/v1/datasources/{id}/semantic/auto` | Si la fuente aún no tiene modelo, lee el esquema y publica la versión 1 ([modelo automático](MODELO_SEMANTICO.md#modelo-automático-al-conectar)); si ya tiene uno, lo devuelve sin tocarlo. Responde `VersionInfo`. Es el «Reintentar» de la interfaz cuando la base no respondió al crearla. Errores: 502 `schema_unreadable` (la base no responde, credenciales o driver), 422 `schema_unreadable` (archivo SQLite inexistente o sin tablas visibles), 422 `too_many_tables` (más de 500), 409 `secret_key_changed`. Solo administradores |
| `GET` | `/api/v1/datasources/{id}/semantic/versions/{n}` | Una versión del historial con su modelo |
| `POST` | `/api/v1/datasources/{id}/semantic/import` | `multipart`: archivo `.sql` · `.csv` · `.xlsx` · `.yaml` · `.json`. El formato se detecta por la extensión. Devuelve **vista previa** `{model, diff, warnings}`; no guarda. `diff` trae `added` (`{path, kind}`), `changed` (`{path, field, before, after}`), `missing` (`{path, kind}`: no encontradas, no se borran) y `suggestions` (`{path, field, current, suggested}`: descripciones de la fuente que no pisan las escritas a mano). Extensión desconocida: 422 `unsupported_format`; archivo ilegible: 422 `invalid_file`. Solo administradores |
| `POST` | `/api/v1/datasources/{id}/semantic/introspect` | Lee la base conectada y devuelve vista previa (`schemas`, `tables`, `relationships`, `warnings`); no guarda. Cuerpo opcional: `schemas` (lista), `table_pattern` (comodines `*` y `?`), `sample_values` (hasta 20 valores de columnas de texto de baja cardinalidad; solo con privacidad `samples`, y cada consulta pasa por el guardián). Con más de 500 tablas responde `422 too_many_tables`: hay que filtrar. Solo administración |
| `POST` | `/api/v1/datasources/{id}/semantic/suggest` | Sugerencias de IA (tarea `suggest` del enrutamiento) para descripciones, sinónimos y roles **vacíos**; no guarda ni modifica nada existente. Cuerpo opcional: `tables` (limita a esas tablas). Procesa lotes de hasta 30 columnas, omite las columnas ocultas y solo envía valores de ejemplo con privacidad `samples`. Devuelve una lista de `{path, field, value, confidence}`: `path` es `tabla` o `tabla.columna`, `field` es `description`, `synonyms` (`value` es una lista) o `role`, y `confidence` va de 0 a 1. Sin proveedor o con la IA caída: 502 `ai_unavailable`. Solo administradores |
| `GET` | `/api/v1/datasources/{id}/semantic/export?format=yaml` | Exporta el modelo vigente (`format=yaml` o `json`); reimportarlo da un modelo idéntico |
| `POST` | `/api/v1/datasources/{id}/preview` | Cuerpo `{metric, period?, dimensions?, filters?, granularity?, view_as?}` → `{sql, metric, role, summary_table, reason, period, filters_applied, guard}`, sin IA. Errores de catálogo, de período o de plan: `422` |
| `POST` | `/api/v1/datasources/{id}/validate-sql` | Cuerpo `{sql, view_as?}` → resultado del guardián `{allowed, sql, tables, violations, role}` (para pruebas; solo administradores, porque revela qué columnas están ocultas) |

Ambas usan la última versión del modelo semántico y el rol y atributos del permiso (`grant`) del usuario; `view_as` (`{role, attributes}`) solo lo usan administradores (`403` para los demás). Sin modelo publicado responden `404`.

Leer y publicar el modelo exigen administrador (403 `forbidden` si no): el modelo incluye columnas ocultas y filtros por rol.

## Diagramas del modelo

Todas las rutas exigen sesión y acceso a la fuente (403 `no_access`); la fuente debe tener modelo vigente (404 `semantic_model_not_found`). No se devuelve nada que toque una tabla que el rol del usuario oculta. Reglas en [ADR 0009](adr/0009-diagramas-notas-y-comentarios.md).

| Método | Ruta | Descripción |
|---|---|---|
| `GET` · `POST` | `/api/v1/datasources/{id}/diagrams` | Lista o crea. Cuerpo `{name, tables?, layout?}`; `layout` es `{positions: {tabla: {x, y}}, view: {...}}`. Tablas inexistentes: 422 `tables_not_found` |
| `GET` · `PATCH` · `DELETE` | `/api/v1/datasources/{id}/diagrams/{diagram_id}` | Lee, renombra o guarda tablas y disposición (todo opcional) y borra. Cambiar o borrar: solo el autor o un administrador (403) |
| `GET` · `POST` | `/api/v1/datasources/{id}/notes` | Lista (filtros `target_kind`, `target_ref`) o crea. Cuerpo `{target_kind, target_ref, text}`; `text` hasta 2000 caracteres. Crear: solo editores del modelo (hoy administradores) |
| `GET` · `PATCH` · `DELETE` | `/api/v1/datasources/{id}/notes/{note_id}` | Lee, cambia `{text}` o borra (editar y borrar: editores) |
| `GET` · `POST` | `/api/v1/datasources/{id}/comments` | Lista hilos (filtros `target_kind`, `target_ref`, `resolved`) o abre uno con `{target_kind, target_ref, text}`. Cualquiera con acceso |
| `GET` | `/api/v1/datasources/{id}/comments/{comment_id}` | Un hilo con sus `replies` |
| `POST` | `/api/v1/datasources/{id}/comments/{comment_id}/replies` | Responde `{text}` (hasta 2000 caracteres); devuelve el hilo |
| `POST` | `/api/v1/datasources/{id}/comments/{comment_id}/resolve` · `/reopen` | Marca o desmarca el hilo como resuelto |

`target_kind` es `table`, `column` o `relationship`; `target_ref` es `tabla`, `tabla.columna` o `origen.col->destino.col` (como en `relationships` del modelo). Un destino que no existe en el modelo vigente, o que el rol no ve, responde 422 `target_not_found`. Las notas llegan a la IA en cada pregunta, junto a la descripción de su tabla o columna y con las tablas y columnas ocultas del rol fuera; los comentarios no llegan a ella. Cada comentario trae en `author` el correo de quien lo escribió.

## Proveedores de IA

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/api/v1/providers/catalog` | Catálogo: tipos, categoría, campos (nombre, tipo, obligatorio, secreto), modelos sugeridos, enlace a documentación |
| `GET` | `/api/v1/providers` | Proveedores configurados (secretos enmascarados). Sin ser administrador, `config`, `secrets` y `params` llegan vacíos |
| `POST` | `/api/v1/providers` | Crea: `name`, `kind`, `model`, `config`, `secrets`, `params`, `tasks`. Solo administradores |
| `PATCH` | `/api/v1/providers/{id}` | Actualiza; un secreto solo cambia si se envía. Solo administradores |
| `DELETE` | `/api/v1/providers/{id}` | Elimina. Solo administradores |
| `POST` | `/api/v1/providers/{id}/test` | Prueba la conexión guardada |
| `POST` | `/api/v1/providers/test` | Prueba una configuración **sin guardarla** |
| `GET` | `/api/v1/providers/{id}/models` | Modelos disponibles, si la API del proveedor lo permite |
| `PUT` | `/api/v1/providers/routing` | Asigna tareas (`planner`, `sql`, `answer`, `suggest`) y cadena de respaldo. Cuerpo: `{"tasks": {"sql": "<id>"}, "fallback": ["<id>"]}`. Solo administradores |

Los secretos se guardan cifrados y se devuelven enmascarados (`secrets: {"api_key": "…1234"}`). `config` y `secrets` se validan contra los campos del catálogo del `kind` (422 `invalid_provider`). Solo hay un proveedor `is_default`. Los proveedores con `managed_by = "config"` no se editan ni se eliminan desde la API (409 `managed_by_config`); un nombre repetido da 409 `name_taken`.

`test` (ambas rutas) responde `{"ok", "latency_ms", "error_kind", "message"}`; `error_kind` es `auth`, `quota`, `model_not_found`, `timeout`, `network` o `provider_error` (`null` si `ok`). El cuerpo de `POST /providers/test` es `kind`, `model`, `config`, `secrets` y `params`. Ninguna prueba dura más de 15 s. `models` responde `{"supported", "models", "error_kind", "message"}`: lista modelos en APIs compatibles con OpenAI, Anthropic, Gemini y Ollama; en las demás, `supported: false`.

## Chat y conversaciones

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/v1/chat/stream` | Envía un mensaje y recibe el turno por **SSE** |
| `POST` | `/api/v1/chat` | Igual, sin streaming: devuelve el turno completo (`answered` o `needs_clarification`) en un JSON. Trae `refused: true` si lo pedido no se hace, por ejemplo cambiar datos. Pensado para integraciones |
| `POST` | `/api/v1/chat/{turn_id}/cancel` | Cancela un turno en curso |
| `GET` | `/api/v1/conversations` | Lista del usuario |
| `GET` | `/api/v1/conversations/{id}` | Mensajes con sus eventos |
| `PATCH` | `/api/v1/conversations/{id}` | Renombrar |
| `DELETE` | `/api/v1/conversations/{id}` | Eliminar |
| `PUT` | `/api/v1/conversations/{id}/messages/{mensaje}/rating` | Valora una respuesta propia: `{rating: "up" \| "down" \| null, comment?}` (hasta 1000 caracteres). `mensaje` es el `turn_id` del turno. Responde 204; `null` la quita |
| `GET` | `/api/v1/saved-questions` | Preguntas guardadas del usuario ([detalle](#preguntas-guardadas)) |
| `POST` | `/api/v1/saved-questions` | Guarda la pregunta de una respuesta propia: `{conversation_id, message_id, name}` |
| `DELETE` | `/api/v1/saved-questions/{id}` | Eliminar |
| `GET` | `/api/v1/dashboards` | Tableros propios y compartidos ([detalle](#tableros)) |
| `POST` | `/api/v1/dashboards` | Crea un tablero: `{name, question_ids, shared}` |
| `PATCH` | `/api/v1/dashboards/{id}` | Cambia `name`, `question_ids` (la lista completa, en orden) o `shared` |
| `DELETE` | `/api/v1/dashboards/{id}` | Eliminar; las preguntas guardadas se conservan |
| `GET` | `/api/v1/dashboards/{id}/schedule` | Cuándo lo recibe por correo quien consulta ([detalle](#informes-por-correo)) |
| `PUT` | `/api/v1/dashboards/{id}/schedule` | Programa el envío: `{frequency, day, hour, timezone}` |
| `POST` | `/api/v1/dashboards/{id}/schedule/send` | Lo envía en menos de un minuto (202) |
| `DELETE` | `/api/v1/dashboards/{id}/schedule` | Deja de recibirlo |

Cuerpo de `POST /api/v1/chat/stream`:

```json
{
  "conversation_id": "7d0c…",
  "datasource_id": "a41e…",
  "message": "¿Cuánto vendí?",
  "provider_override": null,
  "view_as": null,
  "user": null
}
```

- `datasource_id` acepta el UUID o el `id` declarado en `askyourdata.yaml` (por ejemplo `"ventas"`).
- `view_as` (`{role, attributes}`) solo lo pueden usar administradores, para probar permisos.
- `user` (`{id, role, attributes}`) es **obligatorio con API key** y se ignora con otras credenciales: es el usuario final en cuyo nombre pregunta la app que integra ([INTEGRACION.md](INTEGRACION.md#identidad-del-usuario-final)).

Respuesta (`text/event-stream`):

```text
event: turn.started
data: {"turn_id":"f3…","conversation_id":"7d0c…"}

event: step
data: {"id":"understand","label":"Entendiendo la pregunta","status":"running"}

event: reasoning
data: {"text":"Preguntan cuánto vendieron: es la métrica ventas_netas. No mencionan período."}

event: clarification
data: {"question":"¿De qué período quieres ver las ventas?","options":["Hoy","Esta semana","Este mes","Mes pasado","Este año","Últimos 30 días"],"slot":"period"}

event: turn.completed
data: {"usage":{"tokens_in":1830,"tokens_out":142,"cost_usd":0.0031},"elapsed_ms":1240}
```

Tras `answer` puede llegar un análisis breve (`analysis.delta` `{text}` y `analysis` `{text, source}`). Es opcional y los clientes ignoran los eventos que no conocen. Todos los eventos: [FLUJO_CONVERSACIONAL.md](FLUJO_CONVERSACIONAL.md#eventos-de-streaming).

- Credenciales: la sesión del usuario, un token de sesión del chat embebido o una **API key con alcance `chat`**. Con key, `user` es obligatorio y se validan fuente, roles permitidos, atributos y presupuesto igual que en `POST /api/v1/chat` (`end_user_required`, `datasource_not_allowed`, `role_required`, `role_not_allowed`, `missing_attributes`); la conversación queda ligada a la key y al `user.id`. Una key no puede cancelar turnos: cierra la conexión para cortarlo.
- La respuesta lleva `Cache-Control: no-cache` y `X-Accel-Buffering: no`, y cada 15 s sin eventos envía un comentario `: keep-alive`.
- Sin `conversation_id` se crea una conversación (su título son los primeros 60 caracteres del mensaje). Si se envía, debe ser del usuario y de la misma fuente de datos (`404 conversation_not_found`, `409 datasource_mismatch`).
- Sin `provider_override` se usa el proveedor por defecto (`422 no_provider` si no hay ninguno).
- Si la fuente aún no tiene modelo semántico y pregunta un **administrador**, el modelo se genera en ese momento desde el esquema ([modelo automático](MODELO_SEMANTICO.md#modelo-automático-al-conectar)); si no se puede, responde el error de `POST /semantic/auto` («No se pudo leer el esquema de la base: …») en vez de `404 semantic_model_not_found`. Para el resto de credenciales sigue siendo `404`. Lo mismo vale para `POST /datasources/{id}/preview` y `/validate-sql`.
- `POST /api/v1/chat/{turn_id}/cancel` (el `turn_id` llega en `turn.started`) detiene el turno en curso del usuario y responde `{"turn_id", "status": "cancelled"}`; el stream termina con `error` `{code: "cancelled", recoverable: true}` y no emite `turn.completed`. Un turno inexistente o ya terminado responde `404 turn_not_found`.

`POST /api/v1/chat` (sin streaming), además de lo descrito en [INTEGRACION.md](INTEGRACION.md):

- `status` es `rejected` cuando el error es `sql_rejected` o `user_config` (el guardián o la configuración rechazó el turno) y `error` en cualquier otro fallo.
- Tiempo máximo del turno: `ASKYOURDATA_CHAT_TIMEOUT_SECONDS` (por defecto 120). Si se supera responde **504** `turn_timeout` y el turno se cancela.

Conversaciones: cada usuario ve solo las suyas (una ajena responde `404`).

- `GET /api/v1/conversations` → `[{id, title, datasource_id, created_at}]`, las más recientes primero.
- `GET /api/v1/conversations/{id}` → lo anterior más `messages: [{id, role, content, events, created_at, rating, rating_comment}]`. `events` guarda los eventos del turno del asistente (sin `answer.delta` ni `analysis.delta`; el evento `analysis` sí se guarda) para reconstruir la conversación.
- `PATCH /api/v1/conversations/{id}` con `{"title"}` renombra; `DELETE` responde `204` y borra también sus mensajes.

#### Preguntas guardadas

Guardan el **plan** que ya respondió una pregunta (o su SQL a la medida, ya reparado), nunca sus datos. Para repetirla, manda `saved_question_id` en `POST /chat` o `POST /chat/stream`; `message` se ignora y se usa el nombre guardado.

- **No llama a la IA:** la respuesta sale de una plantilla, no hay análisis y funciona sin proveedor configurado. Si la consulta ya no es válida (por ejemplo, se quitó la métrica), termina con `error` en vez de intentar otra.
- **Período al día:** `kind: "metric"` recalcula «este mes» en cada ejecución. `kind: "sql"` conserva las fechas escritas en la consulta.
- **Permisos del momento:** el guardián y los filtros por rol se aplican de nuevo; guardar no conserva accesos.
- Cada ejecución queda en la auditoría. Como no gasta IA, se cuenta aparte de los turnos del chat, con un máximo seis veces mayor ([límites](SEGURIDAD.md#límites-de-uso-y-presupuesto)).
- Son de cada usuario (máximo 200; otra persona solo puede ejecutar las que estén en un [tablero compartido](#tableros)) y solo con sesión: con API key o token del chat embebido responde **404** `saved_question_not_found`. Guardar una respuesta sin datos, o anterior a esta función, responde **409** `question_not_saveable`; repetirla con otra fuente, **409** `datasource_mismatch`.

#### Tableros

Un tablero es una lista ordenada de preguntas guardadas propias. No guarda resultados: la página ejecuta cada panel con `POST /chat`, `saved_question_id` e `in_history: false`.

- **`in_history: false`** solo vale con `saved_question_id` y sin `conversation_id` (si no, **422**). El turno no sale en `GET /conversations` y su resultado no se guarda; el registro de auditoría sí.
- Al eliminar una pregunta guardada, sale de los tableros. Una repetida en `question_ids` cuenta una vez.
- **Compartir** (`shared: true`, por defecto `false`): lo ven los demás usuarios con sesión, sin poder cambiarlo. No da acceso a datos: cada panel se ejecuta con el rol y los filtros de quien lo mira.
- `GET` devuelve primero los propios. Cada tablero trae `questions` (sus preguntas), `shared`, `is_owner`, `owner` (correo de quien lo creó) y `hidden_panels`.
- De uno compartido no se incluyen los paneles de fuentes a las que no tienes acceso: `hidden_panels` dice cuántos son, sin nombrarlos. Si no queda ninguno, el tablero no aparece.
- Máximo 50 tableros por usuario (**409** `dashboard_limit`) de hasta 12 paneles, con preguntas propias. Cambiar o eliminar uno ajeno o inexistente responde **404** `dashboard_not_found`; una pregunta ajena, **404** `saved_question_not_found`.

#### Informes por correo

Cualquier persona puede recibir en su correo un tablero que pueda ver, propio o compartido, si el servidor [envía correos](DESPLIEGUE.md#correo).

- `frequency` es `daily`, `weekly` (`day` de 0, lunes, a 6) o `monthly` (`day` de 1 a 31; en un mes más corto, su último día). `hour` va de 0 a 23, en la zona IANA de `timezone`.
- `GET` devuelve `{enabled, email, schedule}`. `schedule` es `null` si no está programado; si lo está, trae además `next_run_at`, `last_sent_at` y `last_error`, el motivo por el que no salió el último.
- El destinatario es siempre el correo de quien lo programa; no se puede elegir otro.
- Cada panel se consulta al enviarlo, sin IA y con los permisos que esa persona tenga entonces. El correo lleva hasta 20 filas por panel y un enlace al tablero.
- Si la app estaba apagada a la hora de un envío, sale uno al volver. Uno que falla no se reintenta hasta la fecha siguiente.
- Si la persona deja de tener acceso al tablero, el envío se borra.
- Sin correo configurado, `PUT` y `send` responden **409** `mail_not_configured`; `send` sin programar, **404** `schedule_not_found`.

## Administración (M3)

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/v1/auth/login` | Correo + contraseña → JWT |
| `GET` | `/api/v1/users` · `POST` · `PATCH` · `DELETE` | Usuarios |
| `PUT` | `/api/v1/users/{id}/grants` | Rol y atributos por fuente de datos |
| `GET` | `/api/v1/audit` | Auditoría (solo administradores), más reciente primero. Filtros: `user_id`, `external_user_id`, `datasource_id`, `api_key_id`, `status` (`ok`, `rejected`, `error`), `rating` (`up`, `down`), `date_from`, `date_to` (fechas `AAAA-MM-DD`, ambas inclusivas). Paginada con `page` y `page_size` (máx. 200) → `{items, total, page, page_size}` |
| `GET` | `/api/v1/audit/export` | Exporta en CSV (UTF-8, hasta 50 000 filas) con los mismos filtros; las celdas que empiezan con `=`, `+`, `-` o `@` se neutralizan |
| `GET` | `/api/v1/audit/{id}/prompts` | Lo enviado a la IA en un turno, sin datos de la base → `{prompts: [{task, messages: [{role, content}]}]}`. `task` es `planner`, `sql`, `answer` o `analysis`. Lista vacía si no se usó la IA; `null` si el turno es anterior a la migración `0017` o ya cumplió su retención; **404** si no existe |
| `GET` | `/api/v1/audit/retention` | Cuánto se guarda la auditoría → `{audit_days, prompts_days, total, oldest}`. `null` es para siempre, el valor inicial |
| `POST` | `/api/v1/audit/retention/preview` | Con `{audit_days, prompts_days}`, cuánto se borraría hoy → `{turns, prompts}`. No borra nada |
| `PUT` | `/api/v1/audit/retention` | Guarda esos plazos y borra lo que ya los cumplió → `{turns, prompts}`. `audit_days` va de 31 a 3650; `prompts_days`, de 1 a 3650. Los dos son obligatorios |

### Usuarios y permisos por fuente

Todas las rutas de `/api/v1/users` exigen un administrador. `POST` recibe `{email, password, is_admin?}` (contraseña de 8 o más caracteres; 409 si el correo ya existe). `PATCH` cambia `email`, `password` o `is_admin`. Cambiar la contraseña cierra las sesiones abiertas de ese usuario. `GET /api/v1/two-factor` devuelve los ids de quienes usan [dos pasos](SEGURIDAD.md#verificación-en-dos-pasos) y `DELETE /api/v1/two-factor/{id}` se los quita a quien perdió su teléfono (409 `self_reset` sobre uno mismo). No se puede eliminar al propio usuario ni dejar el sistema sin administradores (409).

`PUT /api/v1/users/{id}/grants` **reemplaza** los permisos del usuario:

```json
{ "grants": [
  { "datasource_id": "…", "role": "gerente_sucursal", "attributes": { "sucursales": [1, 2] } }
] }
```

- **422** `unknown_role`: el rol no existe en el modelo semántico vigente de la fuente.
- **422** `missing_attributes`: faltan (o están vacíos) atributos que exigen los filtros del rol (`{user.x}`).
- **404** si la fuente no existe. Las fuentes que no aparecen en la lista quedan sin acceso.

Al consultar una fuente (chat o vista previa), el rol y los atributos salen del permiso del usuario autenticado. Sin permiso: **403** `no_access` (los administradores usan el rol por defecto del modelo). `view_as` solo lo aceptan los administradores; los demás reciben **403** `view_as_forbidden`.

## Integraciones (M3)

| Método | Ruta | Credencial | Descripción |
|---|---|---|---|
| `GET` | `/api/v1/api-keys` | Administrador | Lista: nombre, prefijo visible, alcances, fuentes, roles, orígenes, último uso, consumo |
| `POST` | `/api/v1/api-keys` | Administrador | Crea una key; el secreto se devuelve **una sola vez** |
| `PATCH` | `/api/v1/api-keys/{id}` | Administrador | Cambia alcances, fuentes, roles, orígenes, límites o expiración |
| `POST` | `/api/v1/api-keys/{id}/revoke` | Administrador | Revoca la key y todos sus tokens de sesión al instante |
| `POST` | `/api/v1/embed/sessions` | API key con alcance `embed` | `{datasource, origin, user, ttl_seconds?}` → `{token, expires_at}` para el chat embebido |
| `GET` | `/embed/v1/askyourdata.js` | Pública | Script del chat embebido (web component). Carga `askyourdata-widget.js` y `chunks/*` de la misma carpeta (`/embed/v1/*`, públicos, CORS `*`) |
| `GET` | `/api/v1/openapi.json` | Pública | Especificación OpenAPI de la versión `v1` |

**Token de sesión** (`POST /embed/sessions`): `ttl_seconds` por defecto 900, máximo 3600 (422 fuera de rango). `origin` debe estar en los orígenes permitidos de la key (**403** `origin_not_allowed`); la fuente, el rol y los atributos se validan igual que en las llamadas con API key. El token es un JWT con usuario, fuente, rol, atributos, origen, id de la key y alcance `chat`, y solo se acepta en `POST /chat/stream`, `POST /chat/{turn_id}/cancel`, `GET /conversations` y `GET /conversations/{id}`; el resto responde 401. Con token:

- El `Origin` de cada petición debe ser el del token; si falta o es otro, **403** `origin_not_allowed`. CORS solo se concede a los orígenes permitidos de las keys vivas con alcance `embed`.
- Expirado: **401** `token_expired` (el widget pide otro a tu backend). Key revocada, vencida o sin alcance `embed`: **401** `invalid_api_key`, en la siguiente petición.
- Otra fuente distinta de la del token: **403** `datasource_not_allowed`. Las conversaciones son las de la key y el usuario del token; las ajenas responden 404.

Guía completa con ejemplos de backend, widget y SDKs: [INTEGRACION.md](INTEGRACION.md).

## Evaluación (M4)

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/api/v1/evals/runs` | Lanza una corrida del set dorado contra uno o varios proveedores (**202**) |
| `GET` | `/api/v1/evals/runs` | Corridas, la más reciente primero, con su avance y su informe |
| `GET` | `/api/v1/evals/runs/{id}` | Una corrida |

Solo administradores. `POST` recibe `{"provider_ids": [...], "max_calls": N}`; `max_calls` es obligatorio si algún proveedor no es `fake` y debe cubrir las llamadas previstas (**422** `max_calls_required`, con `details.planned_calls`). Solo corre una evaluación a la vez (**409** `eval_in_progress`). Cada corrida devuelve `status` (`running | done | error`), `cases_done`, `cases_total`, `error` y, al terminar, `report`: el informe de `app.eval.report` con exactitud (0 a 1), latencia p50/p95, tokens, costo y los casos fallidos con su SQL esperado y obtenido. El estado de las corridas vive en memoria y se pierde al reiniciar; cada proveedor deja además su `EVAL_RUN` en la base. Para asignar un proveedor a una tarea se usa `PUT /api/v1/providers/routing`.
