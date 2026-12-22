// Levanta AskYourData de verdad (demo «Ventas» y proveedor simulado) y la app anfitriona de
// `examples/integracion/`, cada una en su origen. Requiere `uv` y `embed/dist` construido.
import { execFileSync, spawn } from "node:child_process";
import { cpSync, mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { ASKYOURDATA, FOLDER, HOST } from "./entorno.mjs";

const path = (relative) => fileURLToPath(new URL(relative, import.meta.url));
const backend = path("../../backend");

rmSync(FOLDER, { recursive: true, force: true });
mkdirSync(join(FOLDER, "static/embed"), { recursive: true });
cpSync(path("../dist"), join(FOLDER, "static/embed/v1"), { recursive: true });

const env = {
  ...process.env,
  ASKYOURDATA_DATA_DIR: FOLDER,
  ASKYOURDATA_DATABASE_URL: `sqlite:///${join(FOLDER, "app.db")}`,
  ASKYOURDATA_SECRET_KEY: "llave-de-prueba-" + "x".repeat(32),
  ASKYOURDATA_STATIC_DIR: join(FOLDER, "static"),
  ASKYOURDATA_DEMO: "ventas",
  ASKYOURDATA_CONFIG: "",
};
const uv = (...args) =>
  execFileSync("uv", ["run", "--locked", ...args], { cwd: backend, env, stdio: "inherit" });
uv("alembic", "upgrade", "head");
uv("python", "-m", "app.demo.bootstrap");
uv("python", path("./preparar.py"), FOLDER, HOST);

const uvicorn = (args, extra = {}) =>
  spawn("uv", ["run", "--locked", "uvicorn", ...args], {
    cwd: backend,
    env: { ...env, ...extra },
    stdio: "inherit",
  });
const servers = [uvicorn(["app.main:app", "--port", new URL(ASKYOURDATA).port])];
const stop = () => servers.forEach((server) => server.kill());
process.on("SIGTERM", () => (stop(), process.exit(0)));
process.on("SIGINT", () => (stop(), process.exit(0)));

// La app anfitriona arranca al final: Playwright espera por ella y su página ya necesita el widget.
const ready = () => fetch(`${ASKYOURDATA}/api/v1/health`).then((r) => r.ok, () => false);
while (!(await ready())) await new Promise((resolve) => setTimeout(resolve, 200));
const example = path("../../examples/integracion");
servers.push(
  uvicorn(["app:app", "--app-dir", example, "--port", new URL(HOST).port], {
    ASKYOURDATA_URL: ASKYOURDATA,
    HOST_ORIGIN: HOST,
    ASKYOURDATA_API_KEY_FILE: join(FOLDER, "api_key"),
    ASKYOURDATA_DATASOURCE_FILE: join(FOLDER, "datasource"),
  }),
);
