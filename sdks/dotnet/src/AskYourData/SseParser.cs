using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace AskYourData;

internal static class SseParser
{
    public static async IAsyncEnumerable<TurnEvent> ParseAsync(
        Stream stream, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: false);
        string? type = null;
        var data = new List<string>();

        while (true)
        {
            var line = await reader.ReadLineAsync(cancellationToken).ConfigureAwait(false);
            if (line is null)
            {
                break;
            }

            if (line.Length == 0)
            {
                var ev = ToEvent(type, data);
                type = null;
                data.Clear();
                if (ev is not null) yield return ev;
                continue;
            }

            if (line[0] == ':') continue; // comment / keep-alive

            var colon = line.IndexOf(':');
            var field = colon < 0 ? line : line[..colon];
            var value = colon < 0 ? "" : line[(colon + 1)..];
            if (value.StartsWith(' ')) value = value[1..];
            if (field == "event") type = value;
            else if (field == "data") data.Add(value);
        }

        var last = ToEvent(type, data); // the server closed without the final blank line
        if (last is not null) yield return last;
    }

    private static TurnEvent? ToEvent(string? type, List<string> data)
    {
        if (type is null || data.Count == 0) return null;
        try
        {
            var o = JsonSerializer.Deserialize<JsonElement>(string.Join('\n', data), Json.Options);
            return type switch
            {
                "turn.started" => new TurnStartedEvent(S(o, "turn_id"), S(o, "conversation_id")),
                "step" => new StepEvent(S(o, "id"), S(o, "label"), S(o, "status"), SN(o, "detail")),
                "reasoning" => new ReasoningEvent(S(o, "text")),
                "clarification" => new ClarificationEvent(o.Deserialize<ClarificationData>(Json.Options)!),
                "sql" => new SqlEvent(o.Deserialize<SqlData>(Json.Options)!),
                "result" => new ResultEvent(o.Deserialize<ResultData>(Json.Options)!),
                "answer.delta" => new AnswerDeltaEvent(S(o, "text")),
                "answer" => new AnswerEvent(S(o, "text")),
                "analysis.delta" => new AnalysisDeltaEvent(S(o, "text")),
                "analysis" => new AnalysisEvent(S(o, "text"), S(o, "source")),
                "error" => new ErrorEvent(o.Deserialize<ErrorData>(Json.Options)!),
                "turn.completed" => new TurnCompletedEvent(
                    o.GetProperty("usage").Deserialize<UsageData>(Json.Options)!,
                    o.TryGetProperty("elapsed_ms", out var e) && e.ValueKind == JsonValueKind.Number ? e.GetInt32() : null),
                _ => null, // unknown events are ignored
            };
        }
        catch (Exception ex) when (ex is JsonException or KeyNotFoundException or InvalidOperationException)
        {
            return null;
        }
    }

    private static string S(JsonElement o, string name) => o.GetProperty(name).GetString() ?? "";

    private static string? SN(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
}
