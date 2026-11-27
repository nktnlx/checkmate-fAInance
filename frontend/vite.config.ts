import { defineConfig } from "vite";

// В dev-режиме (pnpm dev) HttpGateway ходит по относительным путям
// (/statements/import, /chat/*) — проксируем их на бэкенд, который слушает
// отдельный порт (uv run uvicorn ..., по умолчанию 8000). В Docker этого
// проксирования не нужно: бэкенд сам отдаёт собранный фронт с одного origin.
export default defineConfig({
  server: {
    proxy: {
      "/statements": "http://localhost:8000",
      "/chat": "http://localhost:8000",
    },
  },
});
