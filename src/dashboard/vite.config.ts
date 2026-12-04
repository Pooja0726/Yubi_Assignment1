import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/market": "http://127.0.0.1:8000",
      "/quotes": "http://127.0.0.1:8000",
      "/inventory": "http://127.0.0.1:8000",
      "/orders": "http://127.0.0.1:8000",
      "/trades": "http://127.0.0.1:8000",
      "/performance": "http://127.0.0.1:8000",
      "/risk": "http://127.0.0.1:8000",
      "/toxicity": "http://127.0.0.1:8000",
      "/comparison": "http://127.0.0.1:8000",
      "/control": "http://127.0.0.1:8000",
      "/ws": {
        target: "ws://127.0.0.1:8000",
        ws: true,
      },
    },
  },
});
