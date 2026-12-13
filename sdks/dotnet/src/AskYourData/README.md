# AskYourData for .NET

Official .NET client for the [AskYourData](https://github.com/jmmana/AskYourData) API: chat, typed SSE streaming and session tokens for the embedded chat. No dependencies beyond the BCL.

```bash
dotnet add package AskYourData --prerelease
```

```csharp
using AskYourData;

using var client = new AskYourDataClient("https://ask.example.com", apiKey, datasource: "sales");
var user = new EndUser("u-42", Role: "analyst");

// One turn, no streaming
Turn turn = await client.ChatAsync(new ChatRequest("Revenue last month?", user));
Console.WriteLine(turn.Answer);

// Streaming
await foreach (TurnEvent ev in client.ChatStreamAsync(new ChatRequest("Top 5 customers", user)))
{
    switch (ev)
    {
        case AnswerDeltaEvent d: Console.Write(d.Text); break;
        case SqlEvent sql: Console.WriteLine(sql.Data.Sql); break;
        case ErrorEvent err: Console.WriteLine(err.Data.Message); break;
    }
}
```

Errors from the API throw `AskYourDataApiException` (`StatusCode`, `Code`, `ApiMessage`, `Details`). Every method takes a `CancellationToken`.

The API key is a server credential: never use it in a browser or a mobile app. For the embedded widget call `CreateEmbedSessionAsync` from your backend and hand only the token to the frontend.

Licensed under Apache-2.0.
