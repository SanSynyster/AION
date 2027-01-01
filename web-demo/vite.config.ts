import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const environment = loadEnv(mode, ".", "");
  return {
    base: environment.VITE_BASE_PATH ?? "./",
    plugins: [react()],
    test: {
      environment: "jsdom",
      setupFiles: ["./tests/setup.ts"],
      clearMocks: true,
    },
  };
});
