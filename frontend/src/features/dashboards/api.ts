import { apiFetch } from "@/features/auth/api";
import type { SavedQuestion } from "@/features/chat/api";
import type { ResultData, SqlData } from "@/features/chat/types";
import { createLimiter } from "./limiter";

/** Igual que en el servidor (`MAX_PANELS`): cada panel es una consulta a la base. */
export const MAX_PANELS = 12;

export interface Dashboard {
  id: string;
  name: string;
  /** Preguntas guardadas, en el orden de los paneles. */
  question_ids: string[];
  /** Las preguntas de `question_ids`; en uno ajeno, solo las de fuentes con acceso. */
  questions: SavedQuestion[];
  /** Lo ven también los demás usuarios, cada uno con sus permisos. */
  shared: boolean;
  /** Solo quien lo creó puede editarlo o eliminarlo. */
  is_owner: boolean;
  /** Correo de quien lo creó. */
  owner: string;
  /** Paneles de fuentes a las que no tienes acceso. */
  hidden_panels: number;
  created_at: string;
}

export interface DashboardDraft {
  name: string;
  question_ids: string[];
  shared: boolean;
}

/** El turno sin streaming (`POST /chat`): solo lo que un panel usa. */
interface TurnOut {
  sql?: Omit<SqlData, "period">;
  period?: SqlData["period"];
  result?: ResultData;
  answer?: string;
  error?: { message: string };
  clarification?: { question: string };
}

export interface PanelData {
  sql: SqlData | null;
  result: ResultData | null;
  answer: string;
}

export async function readJson<T>(response: Response, fallback: string): Promise<T> {
  const body = (await response.json().catch(() => null)) as
    | (T & { error?: { message?: string } })
    | null;
  // El motivo lo dice la API (por ejemplo, que se llegó al máximo).
  if (!response.ok || body === null) throw new Error(body?.error?.message ?? fallback);
  return body;
}

export const send = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export async function listDashboards(): Promise<Dashboard[]> {
  const response = await apiFetch("/api/v1/dashboards");
  const data = await readJson<unknown>(response, "No se pudieron cargar los tableros.");
  return Array.isArray(data) ? (data as Dashboard[]) : [];
}

/** Crea el tablero o, con `id`, cambia su nombre, sus paneles y si se comparte. */
export async function saveDashboard(id: string | null, draft: DashboardDraft): Promise<Dashboard> {
  const response = id
    ? await apiFetch(`/api/v1/dashboards/${id}`, send("PATCH", draft))
    : await apiFetch("/api/v1/dashboards", send("POST", draft));
  return readJson<Dashboard>(response, "No se pudo guardar el tablero.");
}

export async function deleteDashboard(id: string): Promise<void> {
  const response = await apiFetch(`/api/v1/dashboards/${id}`, { method: "DELETE" });
  if (!response.ok) throw new Error("No se pudo eliminar el tablero.");
}

// Un tablero completo no debe lanzar doce consultas a la vez contra la base de la persona.
const limited = createLimiter(3);

/** Ejecuta un panel: sin IA, con los permisos del momento y sin dejar una conversación. */
export function runPanel(question: SavedQuestion): Promise<PanelData> {
  return limited(async () => {
    const response = await apiFetch(
      "/api/v1/chat",
      send("POST", {
        datasource_id: question.datasource_id,
        message: question.name,
        saved_question_id: question.id,
        in_history: false,
      }),
    );
    const fallback = "No se pudo ejecutar la pregunta.";
    const turn = await readJson<TurnOut>(response, fallback);
    const problem = turn.error?.message ?? turn.clarification?.question;
    if (problem) throw new Error(problem);
    return {
      sql: turn.sql ? { ...turn.sql, period: turn.period } : null,
      result: turn.result ?? null,
      answer: turn.answer ?? "",
    };
  });
}
