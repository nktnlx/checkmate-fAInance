import { defineConfig } from "vite";

export default defineConfig({
  server: {
    proxy: {
      "/statements": "http://localhost:8000",
      "/chat": "http://localhost:8000",
    },
  },
});
