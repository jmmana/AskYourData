# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/); las versiones siguen [SemVer](https://semver.org/lang/es/).

## [Sin publicar]

### Añadido

- SDKs oficiales `askyourdata` (Python) y `@askyourdata/client` (TypeScript) en `sdks/`: modelos generados desde `docs/openapi/v1.json`, chat con aclaraciones, streaming SSE tipado y emisión de tokens de sesión del chat embebido.
- App anfitriona de ejemplo en `examples/integracion/` (login de prueba, `/askyourdata-token` y `<askyourdata-chat>`), con el perfil `integracion` de Compose y una prueba E2E de filtros por sucursal y de que la API key no llega al navegador.

### Cambiado

- El proyecto se llama ahora **AskYourData** (antes ChatWithData, y antes ChatIApp) y vive en [jmmana/AskYourData](https://github.com/jmmana/AskYourData). Al ser un proyecto sin publicar, solo se leen los nombres nuevos. Si venías de una versión anterior:
  - Variables de entorno: `CHATWITHDATA_*` (y `CHATIAPP_*` de la v0.1.0) pasan a `ASKYOURDATA_*` (por ejemplo `ASKYOURDATA_SECRET_KEY`).
  - Archivo de configuración: `chatwithdata.yaml` pasa a `askyourdata.yaml`.
  - Imagen: `ghcr.io/jmmana/chatwithdata` pasa a `ghcr.io/jmmana/askyourdata`; el chart de Helm está en `deploy/helm/askyourdata`.
  - API keys: las nuevas empiezan por `ayd_`. Las `cwd_` ya emitidas se siguen verificando; las `chia_` de la v0.1.0 dejan de valer y hay que crearlas de nuevo.
  - Chat embebido: `<chatwithdata-chat>` pasa a `<askyourdata-chat>`, el script a `/embed/v1/askyourdata.js` y las variables CSS a `--askyourdata-*`.
  - SDKs: `chatwithdata` (PyPI) pasa a `askyourdata` y `@chatwithdata/client` (npm) a `@askyourdata/client`.
  - Métricas Prometheus: los prefijos `chatiapp_` y `chatwithdata_` pasan a `askyourdata_`.

## [0.1.0] - 2026-11-27

Primera versión usable: pregunta a tu base de datos en lenguaje natural y recibe una respuesta con su razonamiento a la vista.

### Añadido

- Chat con respuesta en streaming y razonamiento visible; el agente pide el período cuando la pregunta lo necesita, reintenta el plan con el error de verificación y no añade dimensiones que la pregunta no pide.
- Modelo semántico en YAML (métricas, tablas resumidas, relaciones, roles con tablas ocultas y filtros por fila) y pantallas para editarlo, importar la estructura de la base, probar métricas y pedir sugerencias a la IA.
- Guardián de SQL ([sqlguardllm](https://github.com/jmmana/sqlguardllm)): solo `SELECT` permitido por el modelo semántico y el rol del usuario.
- Hub de proveedores de IA con enrutamiento por tarea y respaldo entre proveedores; Ollama local incluido.
- Niveles de privacidad hacia el modelo (`schema`, `aggregates`, `samples`) y defensa contra inyección de prompt directa e indirecta, con pruebas.
- Usuarios y roles, «Ver como», claves de API, auditoría y métricas Prometheus.
- Integración en otras apps: `POST /api/v1/chat` sin streaming, chat embebible (`<askyourdata-chat>` y paquete React) con sesiones de corta duración, contrato `/api/v1` versionado con OpenAPI publicado en `docs/openapi/v1.json` y control de cambios incompatibles en CI.
- Pantalla de evaluación para comparar proveedores y runner de evaluación con planes grabados que corre en CI y exige 100 %.
- Demo «Ventas (demo)» creada al arrancar; imagen única con SQLite y perfiles de Compose para PostgreSQL y Ollama; chart de Helm para Kubernetes probado en `kind`.
- Accesibilidad AA, tema oscuro y diseño responsive, con pruebas E2E en CI.

### Cambiado

- GitHub Models se retira del catálogo de proveedores: GitHub lo cerró el 30 de julio de 2026. La suscripción de Copilot (`github_copilot/`) tampoco se ofrece; el análisis está en `docs/spikes/github-copilot.md`.

### Limitaciones conocidas

- Con modelos pequeños (7B) el planificador puede equivocarse; hay un reintento con el error de verificación, pero conviene un modelo mayor para uso real.
- La verificación manual con un proveedor de pago (10 preguntas de la demo) está pendiente.
- Los SDKs de Python y TypeScript generados desde OpenAPI y la app anfitriona de ejemplo están en desarrollo y no forman parte de esta versión.
