import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

// Only the plain functions in src/lib are unit-tested, so no browser is simulated.
export default defineConfig({
  test: { include: ["src/test/*.test.ts"] },
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
});
