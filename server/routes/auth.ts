import { Router } from "express";
import { apiError, requireAuth, type AuthenticatedRequest } from "../middleware.ts";
import { createToken, db, verifyPassword, verifyToken } from "../store.ts";
import type { AuthUser } from "../types.ts";

export const authRouter = Router();

const REFRESH_COOKIE = "askyourdata_refresh";
const LOGOUT_COOKIE = "askyourdata_logged_out";
const COOKIE_PATH = "/api/v1/auth";
const ACCESS_TTL_SEC = 15 * 60;
const REFRESH_TTL_SEC = 7 * 24 * 60 * 60;

function toUserInfo(u: { id: string; email: string; is_admin: boolean }): AuthUser {
  return { id: u.id, email: u.email, is_admin: u.is_admin };
}

function cookieOptions(req: { secure?: boolean; headers: Record<string, string | string[] | undefined> }, maxAgeSec: number) {
  const proto = req.headers["x-forwarded-proto"];
  const isHttps = req.secure || proto === "https";
  return {
    maxAge: maxAgeSec * 1000,
    path: COOKIE_PATH,
    httpOnly: true,
    secure: Boolean(isHttps),
    sameSite: (isHttps ? "none" : "lax") as "none" | "lax",
  };
}

function sendSession(
  req: { secure?: boolean; headers: Record<string, string | string[] | undefined> },
  res: import("express").Response,
  user: { id: string; email: string; is_admin: boolean },
) {
  const accessToken = createToken(user.id, "access", ACCESS_TTL_SEC);
  const refreshToken = createToken(user.id, "refresh", REFRESH_TTL_SEC);
  res.cookie(REFRESH_COOKIE, refreshToken, cookieOptions(req, REFRESH_TTL_SEC));
  res.clearCookie(LOGOUT_COOKIE, { path: COOKIE_PATH });
  return res.json({
    access_token: accessToken,
    token_type: "bearer",
    expires_in: ACCESS_TTL_SEC,
    user: toUserInfo(user),
  });
}

authRouter.post("/login", (req, res) => {
  const email = typeof req.body?.email === "string" ? req.body.email.trim().toLowerCase() : "";
  const password = typeof req.body?.password === "string" ? req.body.password : "";
  const user = db.users.find((u) => u.email === email);
  if (!user || !verifyPassword(password, user.passwordHash)) {
    return apiError(res, 401, "invalid_credentials", "Correo o contraseña incorrectos.");
  }
  return sendSession(req, res, user);
});

authRouter.post("/refresh", (req, res) => {
  const cookies = (req.cookies ?? {}) as Record<string, string | undefined>;
  const token = cookies[REFRESH_COOKIE];
  if (token) {
    const userId = verifyToken(token, "refresh");
    const user = userId ? db.users.find((u) => u.id === userId) : undefined;
    if (!user) {
      return apiError(res, 401, "invalid_token", "Credencial inválida o expirada.");
    }
    return sendSession(req, res, user);
  }
  if (cookies[LOGOUT_COOKIE] === "1") {
    return apiError(res, 401, "not_authenticated", "No hay sesión activa.");
  }
  const demoAdmin = db.users.find((u) => u.is_admin) ?? db.users[0];
  if (!demoAdmin) {
    return apiError(res, 401, "not_authenticated", "No hay sesión activa.");
  }
  return sendSession(req, res, demoAdmin);
});

authRouter.post("/logout", (req, res) => {
  res.clearCookie(REFRESH_COOKIE, { path: COOKIE_PATH });
  res.cookie(LOGOUT_COOKIE, "1", cookieOptions(req, REFRESH_TTL_SEC));
  return res.status(204).end();
});

authRouter.get("/me", requireAuth, (req: AuthenticatedRequest, res) => {
  return res.json(toUserInfo(req.currentUser!));
});
