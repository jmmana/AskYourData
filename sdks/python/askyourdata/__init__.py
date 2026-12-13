"""Cliente oficial de Python para AskYourData.

Los modelos de la API (`_generated`) salen de `docs/openapi/v1.json`; el cliente de chat, el
streaming y los eventos están escritos a mano.
"""

from ._generated import SPEC_VERSION, CancelOut, EmbedSessionOut, EmbedSessionRequest, EndUser
from .client import AskYourData
from .errors import AskYourDataError
from .events import (
    AnalysisDeltaEvent,
    AnalysisEvent,
    AnswerDeltaEvent,
    AnswerEvent,
    ClarificationEvent,
    ErrorEvent,
    ReasoningEvent,
    ResultEvent,
    SqlEvent,
    StepEvent,
    StreamEvent,
    TurnCompletedEvent,
    TurnStartedEvent,
    UnknownEvent,
)
from .models import Turn

__all__ = [
    "SPEC_VERSION",
    "AnalysisDeltaEvent",
    "AnalysisEvent",
    "AnswerDeltaEvent",
    "AnswerEvent",
    "AskYourData",
    "AskYourDataError",
    "CancelOut",
    "ClarificationEvent",
    "EmbedSessionOut",
    "EmbedSessionRequest",
    "EndUser",
    "ErrorEvent",
    "ReasoningEvent",
    "ResultEvent",
    "SqlEvent",
    "StepEvent",
    "StreamEvent",
    "Turn",
    "TurnCompletedEvent",
    "TurnStartedEvent",
    "UnknownEvent",
]
