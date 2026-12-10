using System.Text.Json;

namespace AskYourData;

/// <summary>End user on whose behalf the integrating app asks.</summary>
/// <param name="Id">Stable id of the user in your system.</param>
/// <param name="Role">Optional role used by the permission rules.</param>
/// <param name="Attributes">Optional attributes (string, number, bool or lists of them).</param>
public sealed record EndUser(string Id, string? Role = null, IReadOnlyDictionary<string, object?>? Attributes = null);

/// <summary>Period the question was resolved to.</summary>
/// <param name="Label">Human-readable label.</param>
/// <param name="Start">Inclusive start.</param>
/// <param name="EndExclusive">Exclusive end.</param>
public sealed record PeriodData(string Label, string Start, string EndExclusive);

/// <summary>SQL generated for the turn.</summary>
/// <param name="Sql">The statement.</param>
/// <param name="Dialect">SQL dialect.</param>
/// <param name="Origin"><c>catalog</c> or <c>llm</c>.</param>
/// <param name="SummaryTable">Summary table used, if any.</param>
/// <param name="FiltersApplied">Filters the permission rules added.</param>
/// <param name="Period">Resolved period.</param>
/// <param name="Metric">Metric the question maps to.</param>
public sealed record SqlData(
    string Sql,
    string Dialect,
    string Origin,
    string? SummaryTable = null,
    IReadOnlyList<string>? FiltersApplied = null,
    PeriodData? Period = null,
    string? Metric = null);

/// <summary>Query result. Each cell is a JSON scalar.</summary>
/// <param name="Columns">Column names.</param>
/// <param name="Rows">Rows of JSON scalars.</param>
/// <param name="Truncated">True when rows were cut.</param>
/// <param name="RowCount">Total row count if known.</param>
/// <param name="ElapsedMs">Query time.</param>
public sealed record ResultData(
    IReadOnlyList<string> Columns,
    IReadOnlyList<IReadOnlyList<JsonElement>> Rows,
    bool Truncated,
    int? RowCount = null,
    int? ElapsedMs = null);

/// <summary>A question the assistant needs answered.</summary>
/// <param name="Question">The question.</param>
/// <param name="Options">Suggested answers.</param>
/// <param name="Slot">Name of the missing slot.</param>
public sealed record ClarificationData(string Question, IReadOnlyList<string>? Options = null, string? Slot = null);

/// <summary>An error inside a turn.</summary>
/// <param name="Code">Machine-readable code.</param>
/// <param name="Message">Message.</param>
/// <param name="Recoverable">Whether retrying may work.</param>
public sealed record ErrorData(string Code, string Message, bool Recoverable);

/// <summary>Token and cost usage of a turn.</summary>
/// <param name="TokensIn">Input tokens.</param>
/// <param name="TokensOut">Output tokens.</param>
/// <param name="CostUsd">Cost in USD.</param>
public sealed record UsageData(int TokensIn, int TokensOut, double CostUsd);

/// <summary>Response of <c>POST /api/v1/chat</c>. When <see cref="Status"/> is <c>needs_clarification</c>, reply in the same conversation.</summary>
/// <param name="ConversationId">Conversation id.</param>
/// <param name="Status"><c>answered</c>, <c>needs_clarification</c>, <c>rejected</c> or <c>error</c>.</param>
/// <param name="Reasoning">Reasoning text.</param>
/// <param name="Clarification">Pending question.</param>
/// <param name="Period">Resolved period.</param>
/// <param name="Sql">Generated SQL.</param>
/// <param name="Result">Query result.</param>
/// <param name="Answer">Final answer.</param>
/// <param name="Usage">Usage.</param>
/// <param name="Error">Error, when status is <c>error</c> or <c>rejected</c>.</param>
public sealed record Turn(
    string ConversationId,
    string Status,
    string? Reasoning = null,
    ClarificationData? Clarification = null,
    PeriodData? Period = null,
    SqlData? Sql = null,
    ResultData? Result = null,
    string? Answer = null,
    UsageData? Usage = null,
    ErrorData? Error = null)
{
    /// <summary>True when the turn finished with an answer.</summary>
    public bool Answered => Status == "answered";

    /// <summary>True when a piece of data is missing.</summary>
    public bool NeedsClarification => Status == "needs_clarification";
}

/// <summary>Response of the cancel endpoint.</summary>
/// <param name="Status">Cancel status.</param>
/// <param name="TurnId">The turn.</param>
public sealed record CancelOut(string Status, string TurnId);

/// <summary>Short-lived session token for the browser widget.</summary>
/// <param name="ExpiresAt">Expiry.</param>
/// <param name="Token">The token.</param>
public sealed record EmbedSessionOut(DateTimeOffset ExpiresAt, string Token);

/// <summary>Parameters of a chat turn.</summary>
/// <param name="Message">The user's question.</param>
/// <param name="User">End user asking.</param>
/// <param name="Datasource">Data source; falls back to the conversation's, then to the client default.</param>
/// <param name="ConversationId">Continue an existing conversation.</param>
public sealed record ChatRequest(string Message, EndUser User, string? Datasource = null, string? ConversationId = null);

/// <summary>Parameters of an embed session.</summary>
/// <param name="Origin">Allowed browser origin.</param>
/// <param name="User">End user.</param>
/// <param name="Datasource">Data source; falls back to the client default.</param>
/// <param name="TtlSeconds">Token lifetime.</param>
public sealed record EmbedSessionRequest(string Origin, EndUser User, string? Datasource = null, int? TtlSeconds = null);
