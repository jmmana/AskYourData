using System.Collections.Concurrent;
using System.Net.Http.Headers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace AskYourData;

/// <summary>
/// Client of the AskYourData API using a server-side API key. Never use the key in a browser or a mobile app;
/// for the embedded chat, issue tokens with <see cref="CreateEmbedSessionAsync"/>.
/// </summary>
public sealed class AskYourDataClient : IDisposable
{
    private const string ApiPrefix = "/api/v1";

    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly string _baseUrl;
    private readonly string _apiKey;
    private readonly string? _datasource;

    // Follow-up turns of a conversation do not repeat the data source.
    private readonly ConcurrentDictionary<string, string> _conversations = new();

    /// <summary>Creates a client.</summary>
    /// <param name="baseUrl">Server URL, for example <c>https://ask.example.com</c>.</param>
    /// <param name="apiKey">Server-side API key, sent as <c>Authorization: Bearer</c>.</param>
    /// <param name="httpClient">Optional client (tests, handlers, proxies). It is not disposed by this client.</param>
    /// <param name="datasource">Default data source.</param>
    public AskYourDataClient(string baseUrl, string apiKey, HttpClient? httpClient = null, string? datasource = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(baseUrl);
        ArgumentException.ThrowIfNullOrEmpty(apiKey);
        _baseUrl = baseUrl.TrimEnd('/');
        _apiKey = apiKey;
        _datasource = datasource;
        _ownsHttp = httpClient is null;
        _http = httpClient ?? new HttpClient { Timeout = TimeSpan.FromSeconds(120) };
    }

    /// <summary>One turn without streaming. If data is missing, <see cref="Turn.Status"/> is <c>needs_clarification</c>.</summary>
    /// <param name="request">The question.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    public async Task<Turn> ChatAsync(ChatRequest request, CancellationToken cancellationToken = default)
    {
        var (body, datasource) = ChatBody(request);
        using var response = await SendAsync("/chat", body, false, cancellationToken).ConfigureAwait(false);
        var turn = await ReadAsync<Turn>(response, cancellationToken).ConfigureAwait(false);
        _conversations[turn.ConversationId] = datasource;
        return turn;
    }

    /// <summary>One turn over SSE: yields typed events as they arrive. Unknown events are skipped.</summary>
    /// <param name="request">The question.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    public async IAsyncEnumerable<TurnEvent> ChatStreamAsync(
        ChatRequest request, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var (body, datasource) = ChatBody(request);
        using var response = await SendAsync("/chat/stream", body, true, cancellationToken).ConfigureAwait(false);
        var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        await foreach (var ev in SseParser.ParseAsync(stream, cancellationToken).ConfigureAwait(false))
        {
            if (ev is TurnStartedEvent started) _conversations[started.ConversationId] = datasource;
            yield return ev;
        }
    }

    /// <summary>Cancels a running turn (the id from <c>turn.started</c>).</summary>
    /// <param name="turnId">Turn id.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    public async Task<CancelOut> CancelAsync(string turnId, CancellationToken cancellationToken = default)
    {
        using var response = await SendAsync($"/chat/{Uri.EscapeDataString(turnId)}/cancel", null, false, cancellationToken)
            .ConfigureAwait(false);
        return await ReadAsync<CancelOut>(response, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Exchanges the API key for a short-lived session token for the browser widget.
    /// Call it from your backend and return only <see cref="EmbedSessionOut.Token"/> to the frontend.
    /// </summary>
    /// <param name="request">Origin, user and lifetime.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    public async Task<EmbedSessionOut> CreateEmbedSessionAsync(
        EmbedSessionRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var body = new Dictionary<string, object?>
        {
            ["datasource"] = ResolveDatasource(request.Datasource, null),
            ["origin"] = request.Origin,
            ["user"] = request.User,
        };
        if (request.TtlSeconds is { } ttl) body["ttl_seconds"] = ttl;
        using var response = await SendAsync("/embed/sessions", body, false, cancellationToken).ConfigureAwait(false);
        return await ReadAsync<EmbedSessionOut>(response, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Disposes the internal <see cref="HttpClient"/> if this client created it.</summary>
    public void Dispose()
    {
        if (_ownsHttp) _http.Dispose();
    }

    private string ResolveDatasource(string? datasource, string? conversationId)
    {
        var resolved = datasource;
        if (resolved is null && conversationId is not null) _conversations.TryGetValue(conversationId, out resolved);
        resolved ??= _datasource;
        return resolved ?? throw new InvalidOperationException("Specify `Datasource` (or set it in the client constructor).");
    }

    private (Dictionary<string, object?> Body, string Datasource) ChatBody(ChatRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        var datasource = ResolveDatasource(request.Datasource, request.ConversationId);
        var body = new Dictionary<string, object?>
        {
            ["datasource_id"] = datasource,
            ["message"] = request.Message,
            ["user"] = request.User,
        };
        if (request.ConversationId is not null) body["conversation_id"] = request.ConversationId;
        return (body, datasource);
    }

    private async Task<HttpResponseMessage> SendAsync(string path, object? body, bool sse, CancellationToken ct)
    {
        using var message = new HttpRequestMessage(HttpMethod.Post, $"{_baseUrl}{ApiPrefix}{path}");
        message.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _apiKey);
        if (sse) message.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
        if (body is not null)
        {
            message.Content = new StringContent(JsonSerializer.Serialize(body, Json.Options), Encoding.UTF8, "application/json");
        }

        var response = await _http.SendAsync(message, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (response.IsSuccessStatusCode) return response;
        try
        {
            var text = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            throw AskYourDataApiException.FromBody((int)response.StatusCode, text);
        }
        finally
        {
            response.Dispose();
        }
    }

    private static async Task<T> ReadAsync<T>(HttpResponseMessage response, CancellationToken ct)
    {
        var text = await response.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        return JsonSerializer.Deserialize<T>(text, Json.Options)
            ?? throw new AskYourDataApiException((int)response.StatusCode, "http_error", "Empty response");
    }
}
