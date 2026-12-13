# AskYourData for .NET

Official .NET client for [AskYourData](https://github.com/jmmana/AskYourData), for your backend: chat, typed SSE streaming and session tokens for the embedded chat. No dependencies beyond the base class library.

> **Beta.** This is a prerelease: the API can change before `0.1.0`. Also available for [Python](https://pypi.org/project/askyourdata/) and [TypeScript](https://www.npmjs.com/package/@askyourdata/client). The page on nuget.org shows the shorter [`src/AskYourData/README.md`](src/AskYourData/README.md); this one is the full guide.

## Install

```bash
dotnet add package AskYourData --prerelease
```

`--prerelease` is needed because the version is a beta. Targets `net8.0`, so it works on .NET 8 and on newer runtimes.

## Quick start

You need a running AskYourData instance ([quick start](https://github.com/jmmana/AskYourData#try-it-in-60-seconds)), the **id of a data source** and an API key.

```csharp
using AskYourData;

using var client = new AskYourDataClient("http://localhost:8080", apiKey, datasource: dataSourceId);
var user = new EndUser("u-123", Role: "gerente_sucursal",
    Attributes: new Dictionary<string, object?> { ["sucursales"] = new[] { 1, 2 } });

Turn turn = await client.ChatAsync(new ChatRequest("How much did I sell this month?", user));
Console.WriteLine($"{turn.Status} | {turn.Answer}");
```

`turn.Status` is `answered`, `needs_clarification`, `rejected` or `error`. When the agent needs one more piece of data, answer in the same conversation; the client remembers the data source:

```csharp
if (turn.NeedsClarification)
{
    Console.WriteLine(turn.Clarification?.Question);
    turn = await client.ChatAsync(new ChatRequest("This month", user, ConversationId: turn.ConversationId));
}
```

## Streaming

`ChatStreamAsync` is an `IAsyncEnumerable<TurnEvent>`. The events are records: `TurnStartedEvent`, `StepEvent`, `ReasoningEvent`, `ClarificationEvent`, `SqlEvent`, `ResultEvent`, `AnswerDeltaEvent`, `AnswerEvent`, `AnalysisDeltaEvent`, `AnalysisEvent`, `ErrorEvent` and `TurnCompletedEvent`.

```csharp
await foreach (TurnEvent ev in client.ChatStreamAsync(new ChatRequest("How much did I sell this month?", user)))
{
    switch (ev)
    {
        case AnswerDeltaEvent d: Console.Write(d.Text); break;
        case SqlEvent sql: Console.WriteLine($"\nSQL: {sql.Data.Sql}"); break;
        case AnswerEvent a: Console.WriteLine($"\nFinal: {a.Text}"); break;
        case ErrorEvent err: Console.WriteLine($"error: {err.Data.Message}"); break;
    }
}
```

A failure of the turn arrives as an `ErrorEvent` inside the stream. The `AnswerEvent` is the final text, after AskYourData checked its figures against the result, so show it over the streamed deltas if they differ. Every method takes a `CancellationToken` to stop a stream or a call.

## Errors

HTTP errors throw `AskYourDataApiException` with `StatusCode`, `Code`, `ApiMessage` and `Details`:

```csharp
try
{
    await client.ChatAsync(new ChatRequest("How much did I sell?", new EndUser("u-1", Role: "root")));
}
catch (AskYourDataApiException ex)
{
    Console.WriteLine($"{(int)ex.StatusCode} {ex.Code}"); // 403 role_not_allowed
}
```

| Status | `Code` | Meaning |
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

The secret is shown once. The key identifies your **application**; `EndUser` says on behalf of which person the question is asked, and AskYourData applies that role's filters inside the ceiling the key sets (allowed data sources, roles, rate and budget). **An API key is a server credential: never put it in a browser or a mobile app, or in a repository.**

## Session token for the embedded chat

From your backend, never from the browser:

```csharp
EmbedSessionOut session = await client.CreateEmbedSessionAsync(
    new EmbedSessionRequest("https://portal.example.com", user));
return session.Token;   // session.ExpiresAt: 15 minutes by default
```

Hand only the token to the `<askyourdata-chat>` widget. The key needs the `embed` scope and the origin must be in its allowed origins.

## Compatibility

| | |
|---|---|
| .NET | `net8.0` target; .NET 8 or newer |
| AskYourData | v0.1.0 (the `/api/v1` contract, [`docs/openapi/v1.json`](https://github.com/jmmana/AskYourData/blob/main/docs/openapi/v1.json)) |
| Streaming with an API key | Needs the server code merged in [#223](https://github.com/jmmana/AskYourData/pull/223); the published `0.1.0` image answers 401 to `ChatStreamAsync` with a key |

## Links

[Repository](https://github.com/jmmana/AskYourData) · [Integration guide](https://github.com/jmmana/AskYourData/blob/main/docs/INTEGRACION.md) · [API](https://github.com/jmmana/AskYourData/blob/main/docs/API.md) · [Releasing the SDKs](https://github.com/jmmana/AskYourData/blob/main/docs/RELEASING-SDKS.md) · [Issues](https://github.com/jmmana/AskYourData/issues) · Apache-2.0

## Development

```bash
cd sdks/dotnet
dotnet test -c Release
dotnet pack src/AskYourData -c Release -o out
```

The version lives only in `Directory.Build.props`. The CI is [`ci-sdk-dotnet.yml`](../../.github/workflows/ci-sdk-dotnet.yml).
