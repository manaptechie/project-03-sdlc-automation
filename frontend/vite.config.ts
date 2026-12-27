import { defineConfig } from "vite";
export default defineConfig({
  base: "/workbench/",
  server: {
    proxy: {
      "/auth": "http://127.0.0.1:8000",
      "/projects": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/retrieval": "http://127.0.0.1:8000",
    },
  },
  build: { outDir: "dist" },
});
