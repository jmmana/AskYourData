import { createElement, useEffect, useState } from "react";
import type { CSSProperties } from "react";
import type { AnswerDetail, ClarificationDetail, ErrorDetail } from "../../src/EmbeddedChat";
import { ChatWithDataChatElement, defineChatWithDataChat, TAG_NAME } from "../../src/element";
import type { GetToken } from "../../src/tokens";

export type { AnswerDetail, ClarificationDetail, ErrorDetail, GetToken };

export interface ChatWithDataChatProps {
  /** Origen de tu ChatWithData, p. ej. `https://chatwithdata.tuempresa.com`. */
  baseUrl: string;
  /** Pide un token de sesión a tu backend; se vuelve a llamar cuando expira. */
  getToken: GetToken;
  lang?: "es" | "en";
  theme?: "auto" | "light" | "dark";
  showSql?: boolean;
  showReasoning?: boolean;
  suggestedQuestions?: string[];
  onAnswer?: (detail: AnswerDetail) => void;
  onClarification?: (detail: ClarificationDetail) => void;
  onError?: (detail: ErrorDetail) => void;
  className?: string;
  /** Tamaño y variables `--chatwithdata-*`: `style={{ "--chatwithdata-accent": "#0a7" }}`. */
  style?: CSSProperties;
}

/** `<chatwithdata-chat>` como componente de React. */
export function ChatWithDataChat({
  baseUrl,
  getToken,
  lang,
  theme,
  showSql,
  showReasoning,
  suggestedQuestions,
  onAnswer,
  onClarification,
  onError,
  className,
  style,
}: ChatWithDataChatProps) {
  defineChatWithDataChat();
  const [element, setElement] = useState<ChatWithDataChatElement | null>(null);

  useEffect(() => {
    if (!element) return;
    element.configure({ getToken, suggestedQuestions });
  }, [element, getToken, suggestedQuestions]);

  useEffect(() => {
    if (!element) return;
    const listeners: [string, ((detail: never) => void) | undefined][] = [
      ["chatwithdata:answer", onAnswer],
      ["chatwithdata:clarification", onClarification],
      ["chatwithdata:error", onError],
    ];
    const bound = listeners.map(([name, handler]) => {
      const listener = (event: Event) => handler?.((event as CustomEvent).detail as never);
      element.addEventListener(name, listener);
      return () => element.removeEventListener(name, listener);
    });
    return () => bound.forEach((unbind) => unbind());
  }, [element, onAnswer, onClarification, onError]);

  return createElement(TAG_NAME, {
    ref: setElement,
    "base-url": baseUrl,
    lang,
    theme,
    "show-sql": showSql === undefined ? undefined : String(showSql),
    "show-reasoning": showReasoning === undefined ? undefined : String(showReasoning),
    className,
    style,
  });
}
