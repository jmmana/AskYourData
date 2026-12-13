namespace AskYourData;

/// <summary>Base type of the events of <c>POST /api/v1/chat/stream</c>.</summary>
public abstract record TurnEvent
{
    /// <summary>The SSE event name, for example <c>answer.delta</c>.</summary>
    public abstract string Type { get; }
}

/// <summary>A turn began. <c>TurnId</c> can be passed to cancel.</summary>
/// <param name="TurnId">Turn id.</param>
/// <param name="ConversationId">Conversation id.</param>
public sealed record TurnStartedEvent(string TurnId, string ConversationId) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "turn.started";
}

/// <summary>Progress step (<c>Status</c>: running, done, warning, error).</summary>
/// <param name="Id">Step id.</param>
/// <param name="Label">Label.</param>
/// <param name="Status">Status.</param>
/// <param name="Detail">Optional detail.</param>
public sealed record StepEvent(string Id, string Label, string Status, string? Detail = null) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "step";
}

/// <summary>Assistant reasoning text.</summary>
/// <param name="Text">Text.</param>
public sealed record ReasoningEvent(string Text) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "reasoning";
}

/// <summary>The assistant needs more information.</summary>
/// <param name="Data">The question.</param>
public sealed record ClarificationEvent(ClarificationData Data) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "clarification";
}

/// <summary>Generated SQL.</summary>
/// <param name="Data">The SQL.</param>
public sealed record SqlEvent(SqlData Data) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "sql";
}

/// <summary>Query result.</summary>
/// <param name="Data">The result.</param>
public sealed record ResultEvent(ResultData Data) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "result";
}

/// <summary>A fragment of the answer being written.</summary>
/// <param name="Text">Fragment.</param>
public sealed record AnswerDeltaEvent(string Text) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "answer.delta";
}

/// <summary>The complete answer.</summary>
/// <param name="Text">Answer.</param>
public sealed record AnswerEvent(string Text) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "answer";
}

/// <summary>A fragment of the analysis being written (after the answer).</summary>
/// <param name="Text">Fragment.</param>
public sealed record AnalysisDeltaEvent(string Text) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "analysis.delta";
}

/// <summary>The complete analysis. It replaces what the deltas showed.</summary>
/// <param name="Text">Analysis.</param>
/// <param name="Source"><c>llm</c> (written by the model) or <c>template</c> (local fallback).</param>
public sealed record AnalysisEvent(string Text, string Source) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "analysis";
}

/// <summary>An error inside the turn (not an HTTP error).</summary>
/// <param name="Data">The error.</param>
public sealed record ErrorEvent(ErrorData Data) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "error";
}

/// <summary>The turn finished.</summary>
/// <param name="Usage">Usage.</param>
/// <param name="ElapsedMs">Elapsed time.</param>
public sealed record TurnCompletedEvent(UsageData Usage, int? ElapsedMs = null) : TurnEvent
{
    /// <inheritdoc />
    public override string Type => "turn.completed";
}
