/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The API serves the build at /demo (api/routes/demo.py). In dev, `npm run dev` proxies the API calls to a local
// uvicorn on port 8000, so the page talks to the real API in both cases.
const api = process.env.API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  base: "/demo/",
  plugins: [react(), tailwindcss()],
  server: {
    proxy: { "/health": api, "/triage": api, "/chat": api, "/feedback": api, "/demo/drift": api, "/demo/quality": api, "/review": api },
  },
  build: { outDir: "dist", assetsDir: "assets", sourcemap: false, assetsInlineLimit: 0 },
  test: { environment: "node", include: ["src/**/*.test.{ts,tsx}"] },
});
