import { apiFetch } from "@/features/auth/api";

export interface MetricInfo {
  name: string;
  label: string;
  description?: string | null;
  requires_period?: boolean;
  default_period?: string | null;
  dimensions?: string[];
}

/**
 * Métricas que el rol de la persona puede consultar (cualquier usuario con acceso a la fuente).
 * Sin acceso o sin modelo responde 404: no hay nada que sugerir.
 */
export async function getMetrics(datasourceId: string): Promise<MetricInfo[]> {
  try {
    const response = await apiFetch(`/api/v1/datasources/${datasourceId}/metrics`);
    if (!response.ok) return [];
    const data = (await response.json()) as { metrics?: MetricInfo[] };
    return data.metrics ?? [];
  } catch {
    return [];
  }
}

export interface SemanticTableSummary {
  name: string;
  description?: string | null;
  primary_key?: string[];
  color?: string | null;
  columns?: {
    name: string;
    type?: string | null;
    role?: string;
    description?: string | null;
    hidden?: boolean;
  }[];
}

export interface SemanticRelationshipSummary {
  from: string;
  to: string;
  type?: string;
}

interface SemanticOut {
  model?: {
    settings?: { locale?: string; currency?: string };
    security?: { roles?: { name: string }[] };
    tables?: SemanticTableSummary[];
    relationships?: SemanticRelationshipSummary[];
  } | null;
}

export interface FormatSettings {
  locale?: string;
  currency?: string;
}

export interface SemanticChatContext {
  format: FormatSettings;
  roles: string[];
  tables: SemanticTableSummary[];
  relationships: SemanticRelationshipSummary[];
}

/** Contexto semántico para el chat (solo administradores tienen acceso al modelo completo). */
export async function getSemanticChatContext(datasourceId: string): Promise<SemanticChatContext> {
  try {
    const response = await apiFetch(`/api/v1/datasources/${datasourceId}/semantic`);
    if (!response.ok) return { format: {}, roles: [], tables: [], relationships: [] };
    const data = (await response.json()) as SemanticOut;
    return {
      format: {
        // Un modelo recién conectado no define formato: `null` pasa a «sin valor».
        locale: data.model?.settings?.locale ?? undefined,
        currency: data.model?.settings?.currency ?? undefined,
      },
      roles: (data.model?.security?.roles ?? []).map((role) => role.name),
      tables: data.model?.tables ?? [],
      relationships: data.model?.relationships ?? [],
    };
  } catch {
    return { format: {}, roles: [], tables: [], relationships: [] };
  }
}

/** Configuración regional del modelo (solo administradores pueden leerlo; los demás usan el valor por defecto). */
export async function getFormatSettings(datasourceId: string): Promise<FormatSettings> {
  const ctx = await getSemanticChatContext(datasourceId);
  return ctx.format;
}

/** Roles del modelo vigente, para «ver como». Leer el modelo completo exige administrador. */
export async function getRoles(datasourceId: string): Promise<string[]> {
  const ctx = await getSemanticChatContext(datasourceId);
  return ctx.roles;
}

export interface SaveTableAnnotationsInput {
  tableName: string;
  description?: string | null;
  color?: string | null;
  columnComments?: Record<string, string | null>;
}

export async function saveSemanticDiagramAnnotations(
  datasourceId: string,
  payload: SaveTableAnnotationsInput,
): Promise<void> {
  const response = await apiFetch(`/api/v1/datasources/${datasourceId}/semantic/annotations`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    // `undefined` no viaja en el JSON: el backend deja ese campo como estaba.
    body: JSON.stringify({
      table: payload.tableName,
      description: payload.description,
      color: payload.color,
      column_descriptions: payload.columnComments,
    }),
  });
  if (!response.ok) {
    throw new Error("No se pudieron guardar los comentarios del modelo.");
  }
}

export interface ConversationSummary {
  id: string;
  title: string;
  datasource_id: string;
  created_at: string;
}

export interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  events?: { type: string; data: unknown }[] | null;
  created_at: string;
  rating?: RatingValue | null;
  rating_comment?: string | null;
}

export type RatingValue = "up" | "down";

export interface Rating {
  value: RatingValue | null;
  comment: string | null;
}

export interface ConversationDetail extends ConversationSummary {
  messages: StoredMessage[];
}

function expectOk(response: Response, message: string): Response {
  if (!response.ok) throw new Error(message);
  return response;
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const response = expectOk(
    await apiFetch("/api/v1/conversations"),
    "No se pudieron cargar las conversaciones.",
  );
  const data: unknown = await response.json();
  return Array.isArray(data) ? (data as ConversationSummary[]) : [];
}

export async function getConversation(id: string): Promise<ConversationDetail> {
  const response = expectOk(
    await apiFetch(`/api/v1/conversations/${id}`),
    "No se pudo abrir la conversación.",
  );
  return (await response.json()) as ConversationDetail;
}

export async function rateAnswer(
  conversationId: string,
  messageId: string,
  rating: Rating,
): Promise<void> {
  expectOk(
    await apiFetch(`/api/v1/conversations/${conversationId}/messages/${messageId}/rating`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ rating: rating.value, comment: rating.comment }),
    }),
    "No se pudo guardar la valoración.",
  );
}

export async function renameConversation(id: string, title: string): Promise<void> {
  expectOk(
    await apiFetch(`/api/v1/conversations/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    }),
    "No se pudo renombrar la conversación.",
  );
}

export async function deleteConversation(id: string): Promise<void> {
  expectOk(
    await apiFetch(`/api/v1/conversations/${id}`, { method: "DELETE" }),
    "No se pudo eliminar la conversación.",
  );
}

export interface SavedQuestion {
  id: string;
  name: string;
  datasource_id: string;
  /** `metric`: el período se recalcula al repetirla; `sql`: lleva las fechas escritas. */
  kind: "metric" | "sql";
  created_at: string;
}

export async function listSavedQuestions(): Promise<SavedQuestion[]> {
  const response = expectOk(
    await apiFetch("/api/v1/saved-questions"),
    "No se pudieron cargar las preguntas guardadas.",
  );
  const data: unknown = await response.json();
  return Array.isArray(data) ? (data as SavedQuestion[]) : [];
}

export async function saveQuestion(
  conversationId: string,
  messageId: string,
  name: string,
): Promise<void> {
  const response = await apiFetch("/api/v1/saved-questions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversationId, message_id: messageId, name }),
  });
  if (response.ok) return;
  // El motivo lo dice la API (por ejemplo, que se llegó al máximo).
  const body = (await response.json().catch(() => null)) as {
    error?: { message?: string };
  } | null;
  throw new Error(body?.error?.message ?? "No se pudo guardar la pregunta.");
}

export async function deleteSavedQuestion(id: string): Promise<void> {
  expectOk(
    await apiFetch(`/api/v1/saved-questions/${id}`, { method: "DELETE" }),
    "No se pudo eliminar la pregunta guardada.",
  );
}

/** Pide al servidor que detenga el turno; si ya terminó (404) no hay nada que hacer. */
export async function cancelTurnOnServer(turnId: string): Promise<void> {
  await apiFetch(`/api/v1/chat/${turnId}/cancel`, { method: "POST" }).catch(() => undefined);
}
