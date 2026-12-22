import { createRequire } from "node:module";
import { HOST } from "./e2e-integracion/entorno.mjs";

// Ver playwright.config.ts: Node no ve las exportaciones con nombre de @playwright/test como ESM.
const { defineConfig, devices } = createRequire(import.meta.url)(
  "@playwright/test",
) as typeof import("@playwright/test");

// La app anfitriona de ejemplo contra AskYourData real. Requiere `uv`, `pnpm run build` (usa dist/)
// y el navegador: `pnpm exec playwright install chromium`.
export default defineConfig({
  testDir: "./e2e-integracion",
  testMatch: "*.spec.ts",
  reporter: "list",
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: "node e2e-integracion/servers.mjs",
    url: HOST,
    timeout: 120_000,
    reuseExistingServer: false,
    gracefulShutdown: { signal: "SIGTERM", timeout: 5_000 },
  },
});
