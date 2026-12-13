import type { NextFunction, Request, Response } from "express";
import { db, verifyToken } from "./store.ts";
import type { StoredUser } from "./types.ts";

export interface AuthenticatedRequest extends Request {
  currentUser?: StoredUser;
}

export function apiError(
  res: Response,
  status: number,
  code: string,
  message: string,
  details: Record<string, unknown> = {},
) {
  return res.status(status).json({ error: { code, message, details } });
}

export function requireAuth(req: AuthenticatedRequest, res: Response, next: NextFunction) {
  const header = req.headers.authorization ?? "";
  const [scheme, token] = header.split(" ");
  if (scheme?.toLowerCase() !== "bearer" || !token) {
    return apiError(res, 401, "not_authenticated", "Falta la credencial Bearer.");
  }
  const userId = verifyToken(token.trim(), "access");
  if (!userId) {
    return apiError(res, 401, "invalid_token", "Credencial inválida o expirada.");
  }
  const user = db.users.find((u) => u.id === userId);
  if (!user) {
    return apiError(res, 401, "invalid_token", "Credencial inválida o expirada.");
  }
  req.currentUser = user;
  return next();
}

export function requireAdmin(req: AuthenticatedRequest, res: Response, next: NextFunction) {
  if (!req.currentUser) {
    return apiError(res, 401, "not_authenticated", "Falta la credencial Bearer.");
  }
  if (!req.currentUser.is_admin) {
    return apiError(res, 403, "forbidden", "Se requiere ser administrador.");
  }
  return next();
}
