using System.Text.Json;

namespace AskYourData;

/// <summary>The API answered with an HTTP error (<c>{"error": {"code", "message", "details"}}</c>).</summary>
public class AskYourDataApiException : Exception
{
    /// <summary>Creates the exception.</summary>
    public AskYourDataApiException(int statusCode, string code, string message, IReadOnlyDictionary<string, JsonElement>? details = null)
        : base($"{statusCode} {code}: {message}")
    {
        StatusCode = statusCode;
        Code = code;
        ApiMessage = message;
        Details = details ?? new Dictionary<string, JsonElement>();
    }

    /// <summary>HTTP status code.</summary>
    public int StatusCode { get; }

    /// <summary>Machine-readable error code (for example <c>unauthorized</c>).</summary>
    public string Code { get; }

    /// <summary>Human-readable message from the API.</summary>
    public string ApiMessage { get; }

    /// <summary>Extra structured details, empty when the API sent none.</summary>
    public IReadOnlyDictionary<string, JsonElement> Details { get; }

    internal static AskYourDataApiException FromBody(int status, string? body)
    {
        JsonElement root = default;
        try
        {
            if (!string.IsNullOrWhiteSpace(body))
            {
                using var doc = JsonDocument.Parse(body);
                root = doc.RootElement.Clone();
            }
        }
        catch (JsonException)
        {
        }

        if (root.ValueKind == JsonValueKind.Object)
        {
            if (root.TryGetProperty("error", out var error) && error.ValueKind == JsonValueKind.Object)
            {
                var details = new Dictionary<string, JsonElement>();
                if (error.TryGetProperty("details", out var d) && d.ValueKind == JsonValueKind.Object)
                {
                    foreach (var p in d.EnumerateObject()) details[p.Name] = p.Value.Clone();
                }

                return new AskYourDataApiException(status, Str(error, "code") ?? "http_error", Str(error, "message") ?? "", details);
            }

            if (root.TryGetProperty("detail", out var detail))
            {
                return new AskYourDataApiException(status, "validation_error", "Invalid request",
                    new Dictionary<string, JsonElement> { ["detail"] = detail.Clone() });
            }
        }

        return new AskYourDataApiException(status, "http_error", $"Unexpected response ({status})");
    }

    private static string? Str(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind != JsonValueKind.Null
            ? (v.ValueKind == JsonValueKind.String ? v.GetString() : v.ToString())
            : null;
}
