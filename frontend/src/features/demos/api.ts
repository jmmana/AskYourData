import { apiFetch } from "@/features/auth/api";

export interface DemoInfo {
  id: string;
  name: string;
  description: string;
  tables: number;
  approx_size_mb: number;
  approx_seconds: number;
  uses_internet: boolean;
  status: "available" | "loaded";
  datasource_id: string | null;
}

export class DemoApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function fail(response: Response): Promise<never> {
  const body = (await response.json().catch(() => null)) as {
    error?: { message?: string };
  } | null;
  throw new DemoApiError(response.status, body?.error?.message ?? "");
}

export async function listDemos(): Promise<DemoInfo[]> {
  const response = await apiFetch("/api/v1/demos");
  if (!response.ok) return fail(response);
  return (await response.json()) as DemoInfo[];
}

/** Genera la demo en el servidor; responde al terminar (unos segundos). */
export async function loadDemo(id: string): Promise<{ datasource_id: string }> {
  const response = await apiFetch(`/api/v1/demos/${encodeURIComponent(id)}`, { method: "POST" });
  if (!response.ok) return fail(response);
  return (await response.json()) as { datasource_id: string };
}
