import { apiFetch, AuthApiError } from "./api";

export interface TwoFactorStatus {
  enabled: boolean;
  recovery_codes_left: number;
}

export interface Enrollment {
  secret: string;
  uri: string;
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await apiFetch(`/api/v1/auth/two-factor${path}`, {
    ...(body !== undefined && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  });
  if (!response.ok) {
    const failed = (await response.json().catch(() => null)) as {
      error?: { message?: string; code?: string };
    } | null;
    throw new AuthApiError(response.status, failed?.error?.message ?? "", failed?.error?.code);
  }
  return (response.status === 204 ? undefined : await response.json()) as T;
}

export const getTwoFactor = () => request<TwoFactorStatus>("");
export const startTwoFactor = (password: string) => request<Enrollment>("/start", { password });
export const enableTwoFactor = (code: string) =>
  request<{ recovery_codes: string[] }>("/enable", { code }).then((r) => r.recovery_codes);
export const disableTwoFactor = (password: string, code: string) =>
  request<void>("/disable", { password, code });
