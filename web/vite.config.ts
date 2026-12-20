import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run dev` serves the page on port 5173 and passes /api on to scripts/run_app.py.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": { target: "http://localhost:8000", ws: true, changeOrigin: false } },
  },
});
