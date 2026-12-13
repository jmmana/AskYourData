# @askyourdata/client

Official TypeScript client for [AskYourData](https://github.com/jmmana/AskYourData), for your backend (Node 18 or newer): chat, typed SSE streaming and session tokens for the embedded chat. ESM only, no dependencies.

> **Beta.** This is a prerelease: the API can change before `0.1.0`. Also available for [Python](https://pypi.org/project/askyourdata/) and [.NET](https://www.nuget.org/packages/AskYourData).

## Install

```bash
npm install @askyourdata/client
```

Until a stable version exists, `latest` and `beta` point to the same version. Once `0.1.0` is out, use `@beta` to stay on prereleases.

## Quick start

You need a running AskYourData instance ([quick start](https://github.com/jmmana/AskYourData#try-it-in-60-seconds)), the **id of a data source** and an API key.

```ts
import { AskYourData } from "@askyourdata/client";

const client = new AskYourData({
  baseUrl: "http://localhost:8080",
  apiKey: process.env.ASKYOURDATA_API_KEY!,
  datasource: process.env.ASKYOURDATA_DATASOURCE, // default; or pass `datasource` on each call
});
const user = { id: "u-123", role: "gerente_sucursal", attributes: { sucursales: [1, 2] } };

const turn = await client.chat({ message: "How much did I sell this month?", user });
console.log(turn.status, turn.answer, turn.sql?.sql);
```

`turn.status` is `answered`, `needs_clarification`, `rejected` or `error`. When the agent needs one more piece of data, answer in the same conversation; the SDK remembers the data source:

```ts
if (turn.status === "needs_clarification") {
  console.log(turn.clarification); // the question and its options
  const next = await client.chat({ message: "This month", conversationId: turn.conversation_id, user });
}
```

## Streaming

`chatStream` is an async iterator of typed events as the agent reasons: `turn.started`, `step`, `reasoning`, `clarification`, `sql`, `result`, `answer.delta`, `answer`, `analysis.delta`, `analysis`, `error` and `turn.completed`.

```ts
for await (const event of client.chatStream({ message: "How much did I sell this month?", user })) {
  if (event.type === "answer.delta") process.stdout.write(event.data.text);
  if (event.type === "sql") console.log("\nSQL:", event.data.sql);
}
```

A failure of the turn arrives as an `error` event inside the stream; an event type the SDK does not know is skipped. The final text of the turn is in the `answer` event: it is the answer after AskYourData checked its figures against the result, so show it over the streamed deltas if they differ. Pass `signal` (an `AbortSignal`) to stop a stream.

## Errors

HTTP errors throw `AskYourDataError` with `status`, `code` and `message`:

```ts
import { AskYourDataError } from "@askyourdata/client";

try {
  await client.chat({ message: "How much did I sell?", user: { id: "u-1", role: "root" } });
} catch (err) {
  if (err instanceof AskYourDataError) console.error(err.status, err.code, err.message); // 403 role_not_allowed ...
  else throw err;
}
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

The secret is shown once. The key identifies your **application**; `user` says on behalf of which person the question is asked, and AskYourData applies that role's filters inside the ceiling the key sets (allowed data sources, roles, rate and budget). **An API key is a server credential: never put it in a browser, a mobile app or a repository.**

## Session token for the embedded chat

From your backend, never from the browser:

```ts
const { token } = await client.createEmbedSession({
  origin: "https://portal.example.com",
  user,
  ttlSeconds: 900, // optional; 15 minutes by default, 1 hour at most
});
```

Hand only the token to the `<askyourdata-chat>` widget. The key needs the `embed` scope and the origin must be in its allowed origins.

## Compatibility

| | |
|---|---|
| Node.js | 18 or newer (uses the global `fetch`; pass `fetch` in the options for another runtime or for tests) |
| Module format | ESM, with bundled `.d.ts` types |
| AskYourData | v0.1.0 (the `/api/v1` contract, [`docs/openapi/v1.json`](https://github.com/jmmana/AskYourData/blob/main/docs/openapi/v1.json)) |
| Streaming with an API key | Needs the server code merged in [#223](https://github.com/jmmana/AskYourData/pull/223); the published `0.1.0` image answers 401 to `chatStream` with a key |

## Links

[Repository](https://github.com/jmmana/AskYourData) · [Integration guide](https://github.com/jmmana/AskYourData/blob/main/docs/INTEGRACION.md) · [API](https://github.com/jmmana/AskYourData/blob/main/docs/API.md) · [Releasing the SDKs](https://github.com/jmmana/AskYourData/blob/main/docs/RELEASING-SDKS.md) · [Issues](https://github.com/jmmana/AskYourData/issues) · Apache-2.0

## Development

`src/generated/types.ts` is generated from `docs/openapi/v1.json` (`node sdks/scripts/generate.mjs`); do not edit it. Then: `pnpm install`, `pnpm run lint`, `pnpm run test`, `pnpm run build`.
