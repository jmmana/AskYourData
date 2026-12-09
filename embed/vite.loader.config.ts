import { defineConfig } from "vite";

// `chatwithdata.js`: cargador clásico (IIFE) que importa el widget de su misma carpeta.
export default defineConfig({
  build: {
    emptyOutDir: false,
    lib: { entry: "src/loader.ts", name: "ChatWithDataLoader", formats: ["iife"], fileName: () => "chatwithdata.js" },
  },
});
