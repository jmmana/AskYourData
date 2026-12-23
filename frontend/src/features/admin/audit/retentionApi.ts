import { apiFetch } from "@/features/auth/api";
import { failure } from "./api";

/** Días que se guarda cada cosa; `null` es para siempre. */
export interface Retention {
  audit_days: number | null;
  prompts_days: number | null;
}

export interface RetentionInfo extends Retention {
  total: number;
  oldest: string | null;
}

/** Turnos que salen de la auditoría y turnos a los que se les quita solo el texto enviado. */
export interface Expired {
  turns: number;
  prompts: number;
}

const url = "/api/v1/audit/retention";

async function send<T>(path: string, method: string, body?: Retention): Promise<T> {
  const response = await apiFetch(path, {
    method,
    ...(body && { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as T;
}

export const getRetention = () => send<RetentionInfo>(url, "GET");
export const previewRetention = (body: Retention) => send<Expired>(`${url}/preview`, "POST", body);
export const saveRetention = (body: Retention) => send<Expired>(url, "PUT", body);
