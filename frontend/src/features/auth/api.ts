export interface AuthUser {
  id: string;
  email: string;
  is_admin: boolean;
}

interface TokenResponse {
  access_token: string;
  expires_in: number;
  user: AuthUser;
}

export class AuthApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public code?: string,
  ) {
    super(message);
  }
}

// El JWT vive solo en memoria: no se escribe en localStorage ni en cookies.
let accessToken: string | null = null;

export function getAccessToken(): string | null {
  return accessToken;
}

export function setAccessToken(token: string | null): void {
  accessToken = token;
}

async function post(path: string, body?: unknown): Promise<Response> {
  return fetch(`/api/v1/auth/${path}`, {
    method: "POST",
    credentials: "same-origin",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
}

async function readSession(response: Response): Promise<AuthUser> {
  const data = (await response.json()) as TokenResponse;
  setAccessToken(data.access_token);
  return data.user;
}

/** `code` es el segundo paso; sin él, una cuenta que lo usa responde `two_factor_required`. */
export async function login(email: string, password: string, code?: string): Promise<AuthUser> {
  const response = await post("login", { email, password, ...(code && { code }) });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as {
      error?: { message?: string; code?: string };
    } | null;
    throw new AuthApiError(
      response.status,
      body?.error?.message ?? "No se pudo iniciar sesión. Inténtalo de nuevo.",
      body?.error?.code,
    );
  }
  return readSession(response);
}

/** Recupera la sesión con la cookie de refresco; devuelve null si no hay sesión. */
export async function refresh(): Promise<AuthUser | null> {
  const response = await post("refresh");
  if (!response.ok) {
    setAccessToken(null);
    return null;
  }
  return readSession(response);
}

/**
 * Pide el usuario y su rol a GET /auth/me con el JWT en memoria.
 * Devuelve null ante un 401 (sesión cerrada); otros errores se propagan.
 */
export async function me(): Promise<AuthUser | null> {
  const response = await fetch("/api/v1/auth/me", {
    credentials: "same-origin",
    headers: { Authorization: `Bearer ${accessToken ?? ""}` },
  });
  if (response.status === 401) {
    setAccessToken(null);
    return null;
  }
  if (!response.ok) throw new AuthApiError(response.status, "No se pudo obtener el usuario.");
  return (await response.json()) as AuthUser;
}

/** Cambia la contraseña propia. Devuelve una sesión nueva: la anterior deja de valer. */
export async function changePassword(current: string, next: string): Promise<void> {
  const response = await apiFetch("/api/v1/auth/password", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ current_password: current, new_password: next }),
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as {
      error?: { message?: string };
    } | null;
    throw new AuthApiError(
      response.status,
      body?.error?.message ?? "No se pudo cambiar la contraseña.",
    );
  }
  await readSession(response);
}

/** Si este servidor envía correos y por tanto se puede recuperar la contraseña. */
export async function canRecoverPassword(): Promise<boolean> {
  const response = await fetch("/api/v1/auth/password/forgot").catch(() => null);
  if (!response?.ok) return false;
  const data = (await response.json().catch(() => null)) as { enabled?: boolean } | null;
  return data?.enabled === true;
}

async function publicPost(path: string, body: unknown): Promise<void> {
  const response = await post(path, body);
  if (response.ok) return;
  const failed = (await response.json().catch(() => null)) as {
    error?: { message?: string; code?: string };
  } | null;
  throw new AuthApiError(response.status, failed?.error?.message ?? "", failed?.error?.code);
}

export const requestPasswordReset = (email: string) => publicPost("password/forgot", { email });
export const resetPassword = (token: string, password: string) =>
  publicPost("password/reset", { token, new_password: password });

export async function logout(): Promise<void> {
  setAccessToken(null);
  await post("logout").catch(() => undefined);
}

/** fetch con el JWT en memoria; ante un 401 intenta refrescar una vez. */
export async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const send = () =>
    fetch(input, {
      ...init,
      headers: { ...init.headers, Authorization: `Bearer ${accessToken ?? ""}` },
    });
  const response = await send();
  if (response.status !== 401) return response;
  return (await refresh()) ? send() : response;
}

export interface LoginProvider {
  id: string;
  name: string;
}

/** Google, Microsoft u otro proveedor configurado. Si falla, queda el correo y la contraseña. */
export async function listLoginProviders(): Promise<LoginProvider[]> {
  const response = await fetch("/api/v1/auth/oidc").catch(() => null);
  if (!response?.ok) return [];
  const data = (await response.json().catch(() => null)) as unknown;
  return Array.isArray(data) ? (data as LoginProvider[]) : [];
}

/** Se abre como página, no con `fetch`: lleva al sitio del proveedor. */
export const loginProviderUrl = (id: string) =>
  `/api/v1/auth/oidc/${encodeURIComponent(id)}/start`;
