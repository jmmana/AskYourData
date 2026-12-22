import type { Rating, StoredMessage } from "./api";
import { requestedView } from "./results/requestedView";
import type { ViewKind } from "./results/shape";
import { initialTurnState, turnReducer } from "./turnReducer";
import type { TurnState, TurnStatus } from "./turnReducer";
import { TURN_EVENT_TYPES } from "./types";
import type { TurnEvent } from "./types";

export interface Message {
  question: string;
  turn: TurnState;
}

function isTurnEvent(event: { type: string }): event is TurnEvent {
  return (TURN_EVENT_TYPES as readonly string[]).includes(event.type);
}

/** Reconstruye el estado de un turno reproduciendo sus eventos guardados. */
export function turnFromEvents(
  events: { type: string; data: unknown }[] | null | undefined,
  fallbackText: string,
): TurnState {
  let state = initialTurnState;
  for (const event of events ?? []) {
    if (isTurnEvent(event)) state = turnReducer(state, event);
  }
  if (!state.answer && !state.clarification && !state.error && fallbackText) {
    state = { ...state, answer: fallbackText, answerFinal: true };
  }
  if (state.status === "streaming" || state.status === "idle") {
    state = { ...state, status: "completed" };
  }
  return state;
}

/** Empareja cada pregunta con la respuesta del asistente que le sigue. */
export function messagesFromStored(messages: StoredMessage[]): Message[] {
  const result: Message[] = [];
  messages.forEach((message, index) => {
    if (message.role !== "user") return;
    const reply = messages[index + 1];
    const turn =
      reply?.role === "assistant"
        ? turnFromEvents(reply.events, reply.content)
        : turnFromEvents(null, "");
    result.push({ question: message.content, turn });
  });
  return result;
}

/** Valoraciones guardadas, por id de respuesta (el `turn_id` del turno es el id de su mensaje). */
export function ratingsFromStored(messages: StoredMessage[]): Record<string, Rating> {
  return Object.fromEntries(
    messages
      .filter((message) => message.rating)
      .map((message) => [
        message.id,
        { value: message.rating ?? null, comment: message.rating_comment ?? null },
      ]),
  );
}

/**
 * La pregunta completa de un intercambio, con sus aclaraciones: tras «¿Cuánto vendí?» → «Este mes»,
 * la respuesta llega con «Este mes», pero lo que se preguntó fue «¿Cuánto vendí? · Este mes».
 */
export function fullQuestion(
  messages: { question: string; turn: { status: TurnStatus } }[],
  index: number,
): string {
  let first = index;
  while (first > 0 && messages[first - 1].turn.status === "clarifying") first--;
  const asked = messages.slice(first, index + 1).map((message) => message.question);
  return asked.join(" · ");
}

/**
 * Vista pedida para cada intercambio de una conversación. Si su pregunta no pide ninguna, se busca
 * hacia atrás en los turnos inmediatamente anteriores que terminaron en aclaración: en «Muéstrame la
 * tabla de ventas…» → «Ventas netas» → «Este año», el resultado llega con la pregunta «Este año»,
 * pero la tabla se pidió al empezar. La cadena se corta en el primer turno que no fue aclaración; si
 * varias preguntas de la cadena piden vista, gana la más reciente.
 */
export function requestedViews(
  messages: { question: string; turn: { status: TurnStatus } }[],
): (ViewKind | null)[] {
  const own = messages.map((message) => requestedView(message.question));
  return own.map((view, index) => {
    if (view) return view;
    for (let before = index - 1; before >= 0; before--) {
      if (messages[before].turn.status !== "clarifying") break;
      if (own[before]) return own[before];
    }
    return null;
  });
}
