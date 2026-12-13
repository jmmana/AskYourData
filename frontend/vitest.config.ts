import { defineConfig, mergeConfig } from "vitest/config";
import viteConfig from "./vite.config.ts";

export default mergeConfig(
  viteConfig,
  defineConfig({
    test: {
      environment: "jsdom",
      globals: true,
      // `e2e/` lo ejecuta Playwright (`pnpm run test:e2e`), no Vitest.
      exclude: ["e2e/**", "node_modules/**"],
      setupFiles: ["./src/test/setup.ts"],
    },
  }),
);
