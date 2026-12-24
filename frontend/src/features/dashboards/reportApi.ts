import { apiFetch } from "@/features/auth/api";
import { readJson, send } from "./api";

export type Frequency = "daily" | "weekly" | "monthly";

export interface ReportDraft {
  frequency: Frequency;
  /** Cada semana: 0 (lunes) a 6. Cada mes: 1 a 31, o el último si el mes no lo tiene. */
  day: number;
  hour: number;
  timezone: string;
}

export interface ReportSchedule extends ReportDraft {
  next_run_at: string;
  last_sent_at: string | null;
  last_error: string | null;
}

export interface ReportStatus {
  /** El servidor envía correos. */
  enabled: boolean;
  email: string;
  schedule: ReportSchedule | null;
}

const url = (dashboardId: string) => `/api/v1/dashboards/${dashboardId}/schedule`;
const FAILED = "No se pudo guardar el envío por correo.";

export async function getReport(dashboardId: string): Promise<ReportStatus> {
  return readJson(await apiFetch(url(dashboardId)), "No se pudo cargar el envío por correo.");
}

export async function saveReport(dashboardId: string, draft: ReportDraft): Promise<ReportStatus> {
  return readJson(await apiFetch(url(dashboardId), send("PUT", draft)), FAILED);
}

export async function sendReportNow(dashboardId: string): Promise<void> {
  const response = await apiFetch(`${url(dashboardId)}/send`, { method: "POST" });
  if (!response.ok) await readJson(response, "No se pudo enviar.");
}

export async function stopReport(dashboardId: string): Promise<void> {
  const response = await apiFetch(url(dashboardId), { method: "DELETE" });
  if (!response.ok) throw new Error(FAILED);
}
