import { createRequire } from "node:module";
import path from "node:path";
import cookieParser from "cookie-parser";
import express from "express";
import {
  apiKeysRouter,
  auditRouter,
  evalsRouter,
  providersRouter,
  usersRouter,
} from "./server/routes/admin.ts";
import { authRouter } from "./server/routes/auth.ts";
import { chatRouter, conversationsRouter } from "./server/routes/chat.ts";
import { datasourcesRouter } from "./server/routes/datasources.ts";
import { semanticRouter } from "./server/routes/semantic.ts";

const app = express();
app.set("trust proxy", true);
app.use(express.json({ limit: "2mb" }));
app.use(cookieParser());

const api = express.Router();
api.get("/health", (_req, res) => {
  res.json({ status: "ok", version: "0.1.0" });
});
api.use("/auth", authRouter);
api.use("/datasources", datasourcesRouter);
api.use("/datasources/:datasourceId/semantic", semanticRouter);
api.use("/providers", providersRouter);
api.use("/chat", chatRouter);
api.use("/conversations", conversationsRouter);
api.use("/users", usersRouter);
api.use("/api-keys", apiKeysRouter);
api.use("/audit", auditRouter);
api.use("/evals", evalsRouter);

app.use("/api/v1", api);

const isProd = process.env.NODE_ENV === "production";
const port = Number(process.env.PORT) || 3000;

async function createViteMiddlewareServer() {
  const req = createRequire(path.resolve("frontend/package.json"));
  const viteMod = req("vite") as typeof import("vite");
  return viteMod.createServer({
    configFile: path.resolve("frontend/vite.config.ts"),
    root: path.resolve("frontend"),
    server: {
      middlewareMode: true,
      hmr: false,
      ws: false,
      allowedHosts: true,
    },
    appType: "spa",
  });
}

async function start() {
  let viteServer: Awaited<ReturnType<typeof createViteMiddlewareServer>> | null = null;

  if (isProd) {
    const distDir = path.resolve("frontend/dist");
    app.use(express.static(distDir));
    app.get("/{*splat}", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  } else {
    const vitePromise = createViteMiddlewareServer()
      .then((vite) => {
        viteServer = vite;
        return vite;
      })
      .catch((err) => {
        console.error("Error al iniciar Vite:", err);
        process.exit(1);
      });

    app.use(async (req, res, next) => {
      try {
        const vite = await vitePromise;
        vite.middlewares(req, res, next);
      } catch (err) {
        next(err);
      }
    });
  }

  const server = app.listen(port, "0.0.0.0", () => {
    console.log(`AskYourData escuchando en http://0.0.0.0:${port}`);
  });

  const shutdown = async () => {
    server.close();
    if (viteServer) {
      await viteServer.close().catch(() => undefined);
    }
    process.exit(0);
  };

  process.once("SIGINT", () => void shutdown());
  process.once("SIGTERM", () => void shutdown());
}

start().catch((err) => {
  console.error("Error al iniciar el servidor:", err);
  process.exit(1);
});
