import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// The built page goes into the Python package, which the host serves on 127.0.0.1; users never need Node.
export default defineConfig({
  plugins: [react()],
  base: "./",
  // The bundle carries third-party code (React, TanStack Query, i18next…) whose licenses must travel with it.
  build: { outDir: "../src/fjotur/web", emptyOutDir: true, assetsDir: "assets", license: { fileName: "THIRD_PARTY_LICENSES.md" } },
  test: { environment: "node", css: true }, // the style sheet as it is, not an empty one: styles.test.ts reads it
});
