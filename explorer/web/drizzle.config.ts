import { defineConfig } from "drizzle-kit";

/**
 * src/db/schema.ts is the single source of truth for the schema (PLAN.md §9.2).
 * `npm run db:generate` writes the SQL that both Drizzle and the Python loader
 * apply, so there is nothing to keep in sync.
 */
export default defineConfig({
  dialect: "sqlite",
  schema: "./src/db/schema.ts",
  out: "./src/db/migrations",
  dbCredentials: { url: process.env.DATABASE_URL ?? "../data/adni.db" },
  strict: true,
  verbose: true,
});
