import { defineConfig } from "vite";

// In dev (pnpm dev), HttpGateway calls relative paths (/statements/import, /chat/*);
// proxy them to the backend's own port (uv run uvicorn, default 8000). Not needed in
// Docker, where the backend serves the built frontend from the same origin.
export default defineConfig({
  server: {
    proxy: {
      "/statements": "http://localhost:8000",
      "/chat": "http://localhost:8000",
    },
  },
});
