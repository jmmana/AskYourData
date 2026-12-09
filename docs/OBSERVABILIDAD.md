# Observabilidad

Para diagnosticar por qué un turno fue lento, caro o falló. Código en `backend/app/observability/`.

## Configuración

| Variable | Por defecto | Efecto |
|---|---|---|
| `CHATWITHDATA_LOG_LEVEL` | `INFO` | Nivel de los logs |
| `CHATWITHDATA_LOG_FORMAT` | `json` | `json` (una línea por registro) o `text` |
| `CHATWITHDATA_OTEL_ENDPOINT` | vacío | Base OTLP/HTTP (`http://colector:4318`). Sin ella no se exportan trazas |
| `CHATWITHDATA_OTEL_SERVICE_NAME` | `chatwithdata` | `service.name` de las trazas |
| `CHATWITHDATA_METRICS_TOKEN` | vacío | Sin token, `/metrics` responde 404 (deshabilitada). Con token exige `Authorization: Bearer <token>` (401 si no coincide) |

## Logs

JSON por línea con `ts`, `level`, `logger`, `message` y, dentro de un turno, `turn_id`,
`conversation_id`, `user` (id interno o externo, nunca el correo) y `stage`. Los registros de etapa
añaden `status`, `duration_ms`, `tokens_in` y `tokens_out`.

El formateador solo emite campos de una lista cerrada: una fila o un secreto pasado en `extra=` se
descarta. El mensaje tapa credenciales con forma conocida y de las excepciones solo salen el tipo y
la pila, sin su mensaje.

## Trazas

Un span `chatwithdata.turn` por turno con un hijo por etapa: `planner`, `verify`, `period`, `builder`,
`compare`, `guard`, `repair`, `executor` y `answer`.

- Turno: `chatwithdata.turn_id`, `chatwithdata.conversation_id`, `chatwithdata.user`, `chatwithdata.role`,
  `chatwithdata.outcome` (`ok`, `clarification`, `error`, `cancelled`), tokens y costo totales.
- Etapas con IA (`planner`, `repair`, `answer`): `llm.provider`, `llm.model`, `llm.tokens.input`,
  `llm.tokens.output`, `llm.cost_usd`.
- Etapas con consulta (`builder`, `guard`, `executor`, `compare`): `db.tables`.

Nunca se registran SQL, preguntas ni filas.

## Métricas

`GET /metrics` (formato Prometheus, fuera de `/api/v1`; está deshabilitada (404) mientras no
definas `CHATWITHDATA_METRICS_TOKEN`; con él exige `Authorization: Bearer <token>`):

| Métrica | Tipo | Etiquetas |
|---|---|---|
| `chatwithdata_turns_total` | contador | `outcome` |
| `chatwithdata_guard_rejections_total` | contador | |
| `chatwithdata_provider_errors_total` | contador | `provider` |
| `chatwithdata_turn_duration_seconds` | histograma | |
| `chatwithdata_stage_duration_seconds` | histograma | `stage` |
| `chatwithdata_llm_tokens_total` | contador | `direction` (`input`, `output`) |
| `chatwithdata_llm_cost_usd_total` | contador | |

## Verlo en local

```bash
echo CHATWITHDATA_OTEL_ENDPOINT=http://otel-collector:4318 >> .env
docker compose --profile observability up --build
```

Jaeger queda en <http://localhost:16686> (servicio `chatwithdata`). El colector usa
`observability/otel-collector.yaml`.
