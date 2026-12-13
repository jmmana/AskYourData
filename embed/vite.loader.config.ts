import { defineConfig } from "vite";

// `askyourdata.js`: cargador clásico (IIFE) que importa el widget de su misma carpeta.
export default defineConfig({
  build: {
    emptyOutDir: false,
    lib: { entry: "src/loader.ts", name: "AskYourDataLoader", formats: ["iife"], fileName: () => "askyourdata.js" },
  },
});
