# askyourdata (Python)

Official Python client for [AskYourData](https://github.com/jmmana/AskYourData), for your backend: chat, typed SSE streaming and session tokens for the embedded chat.

> **Beta.** This is a prerelease: the API can change before `0.1.0`. Also available for [TypeScript](https://www.npmjs.com/package/@askyourdata/client) and [.NET](https://www.nuget.org/packages/AskYourData).

## Install

```bash
pip install --pre askyourdata "httpx<1"
```

`--pre` is needed because the version is a beta. It also lets pip pick `httpx 1.0` development builds, whose client changed and breaks this SDK, so keep `"httpx<1"` until the next release caps it.

Requires Python 3.10 or newer. Dependencies: `httpx` and `pydantic` 2.

## Quick start

You need a running AskYourData instance ([quick start](https://github.com/jmmana/AskYourData#try-it-in-60-seconds)), the **id of a data source** and an API key.

```python
import os
from askyourdata import AskYourData, EndUser

client = AskYourData(base_url="http://localhost:8080", api_key=os.environ["ASKYOURDATA_API_KEY"])
user = EndUser(id="u-123", role="gerente_sucursal", attributes={"sucursales": [1, 2]})

turn = client.chat(
    "How much did I sell this month?", datasource=os.environ["ASKYOURDATA_DATASOURCE"], user=user
)
print(turn.status, turn.answer, turn.sql.sql)
```

`turn.status` is `answered`, `needs_clarification`, `rejected` or `error`. When the agent needs one more piece of data, answer in the same conversation; the SDK remembers the data source:

```python
if turn.needs_clarification:
    print(turn.clarification)  # the question and its options
    turn = client.chat("This month", conversation_id=turn.conversation_id, user=user)
```

## Streaming

`chat_stream` yields typed events as the agent reasons: `turn.started`, `step`, `reasoning`, `clarification`, `sql`, `result`, `answer.delta`, `answer`, `analysis.delta`, `analysis`, `error` and `turn.completed`.

```python
for event in client.chat_stream(
    "How much did I sell this month?", datasource=os.environ["ASKYOURDATA_DATASOURCE"], user=user
):
    if event.type == "answer.delta":
        print(event.data.text, end="")
    elif event.type == "sql":
        print("\nSQL:", event.data.sql)
```

A failure of the turn arrives as an `error` event inside the stream. An event type the SDK does not know arrives as `UnknownEvent`. The final text of the turn is in the `answer` event: it is the answer after AskYourData checked its figures against the result, so show it over the streamed deltas if they differ.

## Errors

HTTP errors raise `AskYourDataError` with `status_code`, `code` and `message`:

```python
from askyourdata import AskYourDataError

try:
    client.chat("How much did I sell?", datasource="...", user=EndUser(id="u-1", role="root"))
except AskYourDataError as err:
    print(err.status_code, err.code, err.message)  # 403 role_not_allowed ...
```

| Status | `code` | Meaning |
|---|---|---|
| 401 | `invalid_api_key` | The key is wrong, revoked or expired |
| 403 | `role_not_allowed`, `datasource_not_allowed` | The key cannot assign that role or query that data source |
| 422 | `role_required`, `missing_attributes`, `end_user_required` | The `user` is incomplete: the role's filters need its attributes |
| 429 | `rate_limited`, `budget_exceeded` | The key's rate limit or monthly budget was reached |

All codes are in the [API reference](https://github.com/jmmana/AskYourData/blob/main/docs/API.md).

## Authentication

Calls use an **API key** that starts with `ayd_`. Create one in the interface (Integrations) or from the container:

```bash
docker compose exec askyourdata docker-entrypoint.sh askyourdata keys create \
  --name "My backend" --scopes chat,embed --datasource <data-source-id> --roles gerente_sucursal
```

The secret is shown once. The key identifies your **application**; `EndUser` says on behalf of which person the question is asked, and AskYourData applies that role's filters inside the ceiling the key sets (allowed data sources, roles, rate and budget). **An API key is a server credential: never put it in a browser, a mobile app or a repository.**

## Session token for the embedded chat

From your backend, never from the browser:

```python
session = client.create_embed_session(
    datasource=os.environ["ASKYOURDATA_DATASOURCE"], origin="https://portal.example.com", user=user
)
return {"token": session.token}  # session.expires_at: 15 minutes by default
```

Hand only the token to the `<askyourdata-chat>` widget. The key needs the `embed` scope and the origin must be in its allowed origins.

## Compatibility

| | |
|---|---|
| Python | 3.10 or newer |
| AskYourData | v0.1.0 (the `/api/v1` contract, [`docs/openapi/v1.json`](https://github.com/jmmana/AskYourData/blob/main/docs/openapi/v1.json)) |
| Streaming with an API key | Needs the server code merged in [#223](https://github.com/jmmana/AskYourData/pull/223); the published `0.1.0` image answers 401 to `chat_stream` with a key |

## Links

[Repository](https://github.com/jmmana/AskYourData) · [Integration guide](https://github.com/jmmana/AskYourData/blob/main/docs/INTEGRACION.md) · [API](https://github.com/jmmana/AskYourData/blob/main/docs/API.md) · [Releasing the SDKs](https://github.com/jmmana/AskYourData/blob/main/docs/RELEASING-SDKS.md) · [Issues](https://github.com/jmmana/AskYourData/issues) · Apache-2.0

## Development

`askyourdata/_generated.py` is generated from `docs/openapi/v1.json` (`node sdks/scripts/generate.mjs`); do not edit it. Then: `pip install -e ".[dev]"`, `pytest`, `ruff check .`, `mypy askyourdata`.
