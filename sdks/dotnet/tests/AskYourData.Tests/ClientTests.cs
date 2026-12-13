using System.Net;
using System.Text;
using System.Text.Json;
using AskYourData;
using Xunit;

namespace AskYourData.Tests;

internal sealed class FakeHandler : HttpMessageHandler
{
    private readonly Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> _respond;

    public FakeHandler(Func<HttpRequestMessage, CancellationToken, Task<HttpResponseMessage>> respond) => _respond = respond;

    public List<(HttpRequestMessage Request, string Body)> Calls { get; } = new();

    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        var body = request.Content is null ? "" : await request.Content.ReadAsStringAsync(cancellationToken);
        Calls.Add((request, body));
        return await _respond(request, cancellationToken);
    }

    public static FakeHandler Json(HttpStatusCode status, string json) =>
        new((_, _) => Task.FromResult(new HttpResponseMessage(status)
        {
            Content = new StringContent(json, Encoding.UTF8, "application/json"),
        }));

    public static FakeHandler Sse(params string[] chunks) =>
        new((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StreamContent(new ChunkedStream(chunks.Select(Encoding.UTF8.GetBytes).ToArray())),
        }));
}

/// <summary>Serves each chunk in its own read, so frames can be split anywhere.</summary>
internal sealed class ChunkedStream : Stream
{
    private readonly Queue<byte[]> _chunks;
    private readonly bool _hangAtEnd;

    public ChunkedStream(byte[][] chunks, bool hangAtEnd = false)
    {
        _chunks = new Queue<byte[]>(chunks);
        _hangAtEnd = hangAtEnd;
    }

    public override async ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
    {
        await Task.Yield();
        cancellationToken.ThrowIfCancellationRequested();
        if (_chunks.Count == 0)
        {
            if (_hangAtEnd) await Task.Delay(Timeout.Infinite, cancellationToken);
            return 0;
        }

        var chunk = _chunks.Dequeue();
        chunk.CopyTo(buffer);
        return chunk.Length;
    }

    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    public override bool CanRead => true;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override void Flush() { }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
}

public class ClientTests
{
    private static readonly EndUser User = new("u1", "analyst");

    private static AskYourDataClient Make(FakeHandler h) =>
        new("https://x.test/", "key-123", new HttpClient(h), datasource: "sales");

    [Fact]
    public async Task Chat_sends_bearer_and_body_and_parses_turn()
    {
        var h = FakeHandler.Json(HttpStatusCode.OK, """
            {"conversation_id":"c1","status":"answered","answer":"42",
             "sql":{"sql":"SELECT 1","dialect":"postgres","origin":"llm","filters_applied":["a"]},
             "result":{"columns":["n"],"rows":[[1],["x"],[null]],"truncated":false,"row_count":3},
             "usage":{"tokens_in":3,"tokens_out":4,"cost_usd":0.5}}
            """);
        using var client = Make(h);

        var turn = await client.ChatAsync(new ChatRequest("hi", User));

        Assert.True(turn.Answered);
        Assert.Equal("42", turn.Answer);
        Assert.Equal("SELECT 1", turn.Sql!.Sql);
        Assert.Equal(new[] { "a" }, turn.Sql.FiltersApplied);
        Assert.Equal(3, turn.Result!.Rows.Count);
        Assert.Equal(1, turn.Result.Rows[0][0].GetInt32());
        Assert.Equal(JsonValueKind.Null, turn.Result.Rows[2][0].ValueKind);
        Assert.Equal(0.5, turn.Usage!.CostUsd);

        var (req, body) = Assert.Single(h.Calls);
        Assert.Equal("https://x.test/api/v1/chat", req.RequestUri!.ToString());
        Assert.Equal("Bearer key-123", req.Headers.Authorization!.ToString());
        using var doc = JsonDocument.Parse(body);
        Assert.Equal("sales", doc.RootElement.GetProperty("datasource_id").GetString());
        Assert.Equal("hi", doc.RootElement.GetProperty("message").GetString());
        Assert.Equal("u1", doc.RootElement.GetProperty("user").GetProperty("id").GetString());
        Assert.False(doc.RootElement.TryGetProperty("conversation_id", out _));
    }

    [Fact]
    public async Task Chat_remembers_datasource_for_the_conversation()
    {
        var h = FakeHandler.Json(HttpStatusCode.OK, """{"conversation_id":"c1","status":"needs_clarification","clarification":{"question":"which?","options":["a","b"]}}""");
        using var client = new AskYourDataClient("https://x.test", "k", new HttpClient(h));

        var turn = await client.ChatAsync(new ChatRequest("q", User, Datasource: "ds9"));
        Assert.True(turn.NeedsClarification);
        await client.ChatAsync(new ChatRequest("a", User, ConversationId: "c1"));

        using var doc = JsonDocument.Parse(h.Calls[1].Body);
        Assert.Equal("ds9", doc.RootElement.GetProperty("datasource_id").GetString());
        Assert.Equal("c1", doc.RootElement.GetProperty("conversation_id").GetString());
    }

    [Fact]
    public async Task Missing_datasource_throws()
    {
        using var client = new AskYourDataClient("https://x.test", "k", new HttpClient(FakeHandler.Json(HttpStatusCode.OK, "{}")));
        var stream = client.ChatStreamAsync(new ChatRequest("q", User));
        await Assert.ThrowsAsync<InvalidOperationException>(async () => { await foreach (var _ in stream) { } });
        await Assert.ThrowsAsync<InvalidOperationException>(() => client.ChatAsync(new ChatRequest("q", User)));
    }

    [Fact]
    public async Task Api_error_maps_to_exception()
    {
        var h = FakeHandler.Json(HttpStatusCode.Unauthorized, """{"error":{"code":"unauthorized","message":"bad key","details":{"hint":"x"}}}""");
        using var client = Make(h);

        var ex = await Assert.ThrowsAsync<AskYourDataApiException>(() => client.ChatAsync(new ChatRequest("q", User)));

        Assert.Equal(401, ex.StatusCode);
        Assert.Equal("unauthorized", ex.Code);
        Assert.Equal("bad key", ex.ApiMessage);
        Assert.Equal("x", ex.Details["hint"].GetString());
    }

    [Fact]
    public async Task Validation_and_unexpected_errors_map()
    {
        using var v = Make(FakeHandler.Json(HttpStatusCode.UnprocessableEntity, """{"detail":[{"msg":"bad"}]}"""));
        var ex = await Assert.ThrowsAsync<AskYourDataApiException>(() => v.CancelAsync("t"));
        Assert.Equal("validation_error", ex.Code);
        Assert.Equal(422, ex.StatusCode);
        Assert.True(ex.Details.ContainsKey("detail"));

        using var u = Make(FakeHandler.Json(HttpStatusCode.BadGateway, "<html>nope</html>"));
        var ex2 = await Assert.ThrowsAsync<AskYourDataApiException>(() => u.CancelAsync("t"));
        Assert.Equal("http_error", ex2.Code);
        Assert.Equal(502, ex2.StatusCode);
    }

    [Fact]
    public async Task Stream_http_error_throws_before_events()
    {
        using var client = Make(FakeHandler.Json(HttpStatusCode.Forbidden, """{"error":{"code":"forbidden","message":"no"}}"""));
        var ex = await Assert.ThrowsAsync<AskYourDataApiException>(async () =>
        {
            await foreach (var _ in client.ChatStreamAsync(new ChatRequest("q", User))) { }
        });
        Assert.Equal("forbidden", ex.Code);
    }

    [Fact]
    public async Task Cancel_and_embed_session()
    {
        var h = new FakeHandler((req, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StringContent(req.RequestUri!.AbsolutePath.EndsWith("cancel")
                ? """{"status":"cancelled","turn_id":"t 1"}"""
                : """{"expires_at":"2030-01-01T00:00:00Z","token":"tok"}""", Encoding.UTF8, "application/json"),
        }));
        using var client = Make(h);

        var c = await client.CancelAsync("t 1");
        Assert.Equal("t 1", c.TurnId);
        Assert.Equal("/api/v1/chat/t%201/cancel", h.Calls[0].Request.RequestUri!.AbsolutePath);
        Assert.Equal("", h.Calls[0].Body);

        var s = await client.CreateEmbedSessionAsync(new EmbedSessionRequest("https://app.test", User, TtlSeconds: 60));
        Assert.Equal("tok", s.Token);
        Assert.Equal(2030, s.ExpiresAt.Year);
        using var doc = JsonDocument.Parse(h.Calls[1].Body);
        Assert.Equal(60, doc.RootElement.GetProperty("ttl_seconds").GetInt32());
        Assert.Equal("https://app.test", doc.RootElement.GetProperty("origin").GetString());
        Assert.Equal("sales", doc.RootElement.GetProperty("datasource").GetString());
    }

    [Fact]
    public async Task Stream_parses_every_event_type()
    {
        var sse = string.Concat(
            "event: turn.started\ndata: {\"turn_id\":\"t1\",\"conversation_id\":\"c1\"}\n\n",
            "event: step\ndata: {\"id\":\"s\",\"label\":\"Plan\",\"status\":\"running\",\"detail\":\"d\"}\n\n",
            "event: reasoning\ndata: {\"text\":\"think\"}\n\n",
            "event: clarification\ndata: {\"question\":\"q?\",\"options\":[\"a\"],\"slot\":\"period\"}\n\n",
            "event: sql\ndata: {\"sql\":\"SELECT 1\",\"dialect\":\"postgres\",\"origin\":\"catalog\",\"period\":{\"label\":\"May\",\"start\":\"2026-05-01\",\"end_exclusive\":\"2026-06-01\"}}\n\n",
            "event: result\ndata: {\"columns\":[\"a\"],\"rows\":[[1.5]],\"truncated\":true,\"elapsed_ms\":7}\n\n",
            "event: answer.delta\ndata: {\"text\":\"Hel\"}\n\n",
            "event: answer\ndata: {\"text\":\"Hello\"}\n\n",
            "event: error\ndata: {\"code\":\"boom\",\"message\":\"m\",\"recoverable\":true}\n\n",
            "event: turn.completed\ndata: {\"usage\":{\"tokens_in\":1,\"tokens_out\":2,\"cost_usd\":0.1},\"elapsed_ms\":99}\n\n");
        var events = await Collect(Make(FakeHandler.Sse(sse)));

        Assert.Equal(
            new[] { "turn.started", "step", "reasoning", "clarification", "sql", "result", "answer.delta", "answer", "error", "turn.completed" },
            events.Select(e => e.Type).ToArray());
        Assert.Equal(new TurnStartedEvent("t1", "c1"), events[0]);
        Assert.Equal(new StepEvent("s", "Plan", "running", "d"), events[1]);
        Assert.Equal("think", ((ReasoningEvent)events[2]).Text);
        var cl = ((ClarificationEvent)events[3]).Data;
        Assert.Equal("period", cl.Slot);
        Assert.Equal(new[] { "a" }, cl.Options);
        var sql = ((SqlEvent)events[4]).Data;
        Assert.Equal("catalog", sql.Origin);
        Assert.Equal("2026-06-01", sql.Period!.EndExclusive);
        var res = ((ResultEvent)events[5]).Data;
        Assert.True(res.Truncated);
        Assert.Equal(7, res.ElapsedMs);
        Assert.Equal(1.5, res.Rows[0][0].GetDouble());
        Assert.Equal("Hel", ((AnswerDeltaEvent)events[6]).Text);
        Assert.Equal("Hello", ((AnswerEvent)events[7]).Text);
        Assert.Equal(new ErrorData("boom", "m", true), ((ErrorEvent)events[8]).Data);
        var done = (TurnCompletedEvent)events[9];
        Assert.Equal(2, done.Usage.TokensOut);
        Assert.Equal(99, done.ElapsedMs);
    }

    [Fact]
    public async Task Stream_handles_split_chunks_crlf_keepalive_and_unknown_events()
    {
        var chunks = new[]
        {
            ": keep-alive\n\nevent: turn.sta",
            "rted\r\ndata: {\"turn_id\":\"t1\",",
            "\"conversation_id\":\"c1\"}\r\n\r\n: ping\n\nevent: future.thing\ndata: {}\n\n",
            "event: answer.delta\ndata: {\"te",
            "xt\":\"a\\u00e9\"}\n",
            "\n",
            "event: answer\ndata: {\"text\":\"no blank line at end\"}",
        };
        var events = await Collect(Make(FakeHandler.Sse(chunks)));

        Assert.Collection(events,
            e => Assert.Equal(new TurnStartedEvent("t1", "c1"), e),
            e => Assert.Equal("aé", ((AnswerDeltaEvent)e).Text),
            e => Assert.Equal("no blank line at end", ((AnswerEvent)e).Text));
    }

    [Fact]
    public async Task Stream_parses_analysis_events_and_works_without_them()
    {
        const string answer = "event: answer\ndata: {\"text\":\"Hello\"}\n\n";
        const string done = "event: turn.completed\ndata: {\"usage\":{\"tokens_in\":1,\"tokens_out\":1,\"cost_usd\":0}}\n\n";
        var with = await Collect(Make(FakeHandler.Sse(string.Concat(
            answer,
            "event: analysis.delta\ndata: {\"text\":\"Up \"}\n\n",
            "event: analysis\ndata: {\"text\":\"Up 12 %.\",\"source\":\"template\"}\n\n",
            done))));
        Assert.Equal(new[] { "answer", "analysis.delta", "analysis", "turn.completed" }, with.Select(e => e.Type).ToArray());
        Assert.Equal("Up ", ((AnalysisDeltaEvent)with[1]).Text);
        Assert.Equal(new AnalysisEvent("Up 12 %.", "template"), with[2]);

        var without = await Collect(Make(FakeHandler.Sse(string.Concat(answer, done))));
        Assert.Equal(new[] { "answer", "turn.completed" }, without.Select(e => e.Type).ToArray());
    }

    [Fact]
    public async Task Stream_skips_malformed_data()
    {
        var events = await Collect(Make(FakeHandler.Sse("event: answer\ndata: {oops\n\nevent: answer\ndata: {\"text\":\"ok\"}\n\n")));
        Assert.Equal("ok", Assert.IsType<AnswerEvent>(Assert.Single(events)).Text);
    }

    [Fact]
    public async Task Stream_sends_accept_header_and_remembers_conversation()
    {
        var h = new FakeHandler((req, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = req.RequestUri!.AbsolutePath.EndsWith("stream")
                ? new StreamContent(new ChunkedStream(new[] { Encoding.UTF8.GetBytes("event: turn.started\ndata: {\"turn_id\":\"t\",\"conversation_id\":\"c9\"}\n\n") }))
                : new StringContent("""{"conversation_id":"c9","status":"answered"}""", Encoding.UTF8, "application/json"),
        }));
        using var client = new AskYourDataClient("https://x.test", "k", new HttpClient(h));

        await foreach (var _ in client.ChatStreamAsync(new ChatRequest("q", User, Datasource: "dsS"))) { }
        await client.ChatAsync(new ChatRequest("again", User, ConversationId: "c9"));

        Assert.Contains(h.Calls[0].Request.Headers.Accept, a => a.MediaType == "text/event-stream");
        using var doc = JsonDocument.Parse(h.Calls[1].Body);
        Assert.Equal("dsS", doc.RootElement.GetProperty("datasource_id").GetString());
    }

    [Fact]
    public async Task Cancellation_stops_the_stream()
    {
        var h = new FakeHandler((_, _) => Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK)
        {
            Content = new StreamContent(new ChunkedStream(
                new[] { Encoding.UTF8.GetBytes("event: answer.delta\ndata: {\"text\":\"a\"}\n\n") }, hangAtEnd: true)),
        }));
        using var client = Make(h);
        using var cts = new CancellationTokenSource();

        var seen = 0;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (var _ in client.ChatStreamAsync(new ChatRequest("q", User), cts.Token))
            {
                seen++;
                cts.Cancel();
            }
        });
        Assert.Equal(1, seen);
    }

    [Fact]
    public async Task Cancellation_propagates_to_the_request()
    {
        var h = new FakeHandler(async (_, ct) =>
        {
            await Task.Delay(Timeout.Infinite, ct);
            return new HttpResponseMessage();
        });
        using var client = Make(h);
        using var cts = new CancellationTokenSource(50);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => client.ChatAsync(new ChatRequest("q", User), cts.Token));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => client.CancelAsync("t", new CancellationToken(true)));
    }

    private static async Task<List<TurnEvent>> Collect(AskYourDataClient client)
    {
        using var c = client;
        var list = new List<TurnEvent>();
        await foreach (var e in c.ChatStreamAsync(new ChatRequest("q", User))) list.Add(e);
        return list;
    }
}
