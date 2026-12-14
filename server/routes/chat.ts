import crypto from "node:crypto";
import { Router } from "express";
import { apiError, requireAuth, type AuthenticatedRequest } from "../middleware.ts";
import { runChatTurn } from "../queryEngine.ts";
import { db, getCurrentModel } from "../store.ts";
import type { StoredConversation, StoredProvider } from "../types.ts";

export const chatRouter = Router();
export const conversationsRouter = Router();

chatRouter.use(requireAuth);
conversationsRouter.use(requireAuth);

function resolveIdentityForChat(
  user: AuthenticatedRequest["currentUser"],
  datasourceId: string,
  defaultRole: string | null | undefined,
  viewAs?: { role?: string | null; attributes?: Record<string, unknown> } | null,
) {
  if (user?.is_admin && viewAs?.role) {
    return { role: viewAs.role, attributes: viewAs.attributes ?? {} };
  }
  const grant = user?.grants.find((g) => g.datasource_id === datasourceId);
  if (grant) return { role: grant.role, attributes: grant.attributes };
  if (user?.is_admin) return { role: defaultRole ?? null, attributes: {} };
  return { role: null, attributes: {} };
}

function chooseProvider(overrideId?: string | null): StoredProvider | null {
  if (overrideId) {
    return db.providers.find((p) => p.id === overrideId) ?? null;
  }
  return db.providers.find((p) => p.is_default) ?? db.providers[0] ?? null;
}

chatRouter.post("/stream", async (req: AuthenticatedRequest, res) => {
  const body = (req.body ?? {}) as {
    conversation_id?: string | null;
    datasource_id?: string;
    message?: string;
    provider_override?: string | null;
    view_as?: { role?: string | null; attributes?: Record<string, unknown> } | null;
  };

  if (!body.datasource_id || !body.message?.trim()) {
    return apiError(res, 422, "validation_error", "datasource_id y message son obligatorios.");
  }
  const ds = db.datasources.find((d) => d.id === body.datasource_id);
  if (!ds) return apiError(res, 404, "datasource_not_found", "La fuente de datos no existe");
  const current = getCurrentModel(ds.id);
  if (!current) {
    return apiError(res, 404, "semantic_model_not_found", "La fuente aún no tiene modelo semántico");
  }
  const provider = chooseProvider(body.provider_override);
  if (!provider) {
    return apiError(res, 422, "no_provider", "No hay un proveedor de IA configurado");
  }

  let conversation: StoredConversation | undefined;
  if (body.conversation_id) {
    conversation = db.conversations.find(
      (c) => c.id === body.conversation_id && c.user_id === req.currentUser?.id,
    );
    if (!conversation) {
      return apiError(res, 404, "conversation_not_found", "La conversación no existe");
    }
    if (conversation.datasource_id !== ds.id) {
      return apiError(res, 409, "datasource_mismatch", "La conversación es de otra fuente de datos");
    }
  } else {
    conversation = {
      id: crypto.randomUUID(),
      user_id: req.currentUser?.id ?? null,
      title: body.message.trim().slice(0, 60),
      datasource_id: ds.id,
      created_at: new Date().toISOString(),
      messages: [],
    };
    db.conversations.unshift(conversation);
  }

  const userMsgId = crypto.randomUUID();
  conversation.messages.push({
    id: userMsgId,
    role: "user",
    content: body.message.trim(),
    events: null,
    created_at: new Date().toISOString(),
  });

  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders();

  const turnId = crypto.randomUUID();
  const state = { owner: req.currentUser!.id, cancelled: false };
  db.activeTurns.set(turnId, state);

  res.on("close", () => {
    if (!res.writableEnded) {
      state.cancelled = true;
    }
  });

  const emit = (type: string, data: unknown) => {
    if (!res.writableEnded) {
      res.write(`event: ${type}\ndata: ${JSON.stringify(data)}\n\n`);
    }
  };

  const identity = resolveIdentityForChat(
    req.currentUser,
    ds.id,
    current.model.security?.default_role,
    body.view_as,
  );

  const priorHistory = conversation.messages.slice(0, -1);

  try {
    const outcome = await runChatTurn({
      turnId,
      conversationId: conversation.id,
      datasource: ds,
      model: current.model,
      semanticVersion: current.version,
      provider,
      role: identity.role,
      attributes: identity.attributes,
      message: body.message.trim(),
      history: priorHistory,
      emit,
      isCancelled: () => state.cancelled,
    });

    conversation.messages.push({
      id: turnId,
      role: "assistant",
      content: outcome.assistantContent,
      events: outcome.events,
      created_at: new Date().toISOString(),
    });

    db.audit.unshift({
      id: crypto.randomUUID(),
      created_at: new Date().toISOString(),
      status: outcome.status,
      error_code: outcome.errorCode,
      user_id: req.currentUser?.id ?? null,
      user_email: req.currentUser?.email ?? null,
      external_user_id: null,
      api_key_id: null,
      api_key_name: null,
      role: identity.role,
      datasource_id: ds.id,
      datasource: ds.name,
      semantic_version: current.version,
      question: body.message.trim(),
      plan: null,
      origin: "catalog",
      sql_candidate: outcome.sqlCandidate,
      sql_final: outcome.sqlFinal,
      filters_applied: null,
      summary_table: outcome.summaryTable,
      row_count: outcome.rowCount,
      provider_kind: provider.kind,
      model: provider.model,
      tokens_in: outcome.tokensIn,
      tokens_out: outcome.tokensOut,
      cost_usd: 0,
      elapsed_ms: outcome.elapsedMs,
    });
  } finally {
    db.activeTurns.delete(turnId);
    if (!res.writableEnded) res.end();
  }
});

chatRouter.post("/:turnId/cancel", (req: AuthenticatedRequest, res) => {
  const turn = db.activeTurns.get(req.params.turnId);
  if (!turn || turn.owner !== req.currentUser?.id) {
    return apiError(res, 404, "turn_not_found", "El turno no existe o ya terminó");
  }
  turn.cancelled = true;
  return res.json({ turn_id: req.params.turnId, status: "cancelled" });
});

conversationsRouter.get("/", (req: AuthenticatedRequest, res) => {
  const mine = db.conversations
    .filter((c) => c.user_id === req.currentUser?.id)
    .map((c) => ({
      id: c.id,
      title: c.title,
      datasource_id: c.datasource_id,
      created_at: c.created_at,
    }));
  return res.json(mine);
});

conversationsRouter.get("/:id", (req: AuthenticatedRequest, res) => {
  const conv = db.conversations.find(
    (c) => c.id === req.params.id && c.user_id === req.currentUser?.id,
  );
  if (!conv) return apiError(res, 404, "conversation_not_found", "La conversación no existe");
  return res.json(conv);
});

conversationsRouter.patch("/:id", (req: AuthenticatedRequest, res) => {
  const conv = db.conversations.find(
    (c) => c.id === req.params.id && c.user_id === req.currentUser?.id,
  );
  if (!conv) return apiError(res, 404, "conversation_not_found", "La conversación no existe");
  const title = typeof req.body?.title === "string" ? req.body.title.trim() : "";
  if (!title) return apiError(res, 422, "validation_error", "El título no puede estar vacío.");
  conv.title = title;
  return res.json({
    id: conv.id,
    title: conv.title,
    datasource_id: conv.datasource_id,
    created_at: conv.created_at,
  });
});

conversationsRouter.delete("/:id", (req: AuthenticatedRequest, res) => {
  const idx = db.conversations.findIndex(
    (c) => c.id === req.params.id && c.user_id === req.currentUser?.id,
  );
  if (idx === -1) return apiError(res, 404, "conversation_not_found", "La conversación no existe");
  db.conversations.splice(idx, 1);
  return res.status(204).end();
});
