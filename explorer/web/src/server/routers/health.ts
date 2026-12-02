/**
 * The step-3 health procedure (PLAN.md §10 row 3).
 *
 * Deliberately more than a `{ ok: true }`: it reports the row counts the
 * loader's verification gate asserts, so "the procedure returns" and "the
 * database the UI will read is the one the gate passed on" are one check.
 */
import { sql } from "drizzle-orm";

import { DB_PATH } from "@/db/client";
import { publicProcedure, router } from "@/server/trpc";

const EXPECTED = {
  experiments: 15,
  models: 75,
  predictions: 27_940,
  routing: 11_176,
} as const;

const TABLES = [
  "experiments",
  "models",
  "predictions",
  "routing",
  "roc_points",
  "calibration",
] as const;

export const healthRouter = router({
  check: publicProcedure.query(({ ctx }) => {
    const counts = Object.fromEntries(
      TABLES.map((table) => {
        const row = ctx.db.get<{ n: number }>(
          sql`SELECT COUNT(*) AS n FROM ${sql.identifier(table)}`,
        );
        return [table, row?.n ?? 0];
      }),
    ) as Record<(typeof TABLES)[number], number>;

    const mismatches = Object.entries(EXPECTED)
      .filter(([table, want]) => counts[table as keyof typeof EXPECTED] !== want)
      .map(([table, want]) => ({
        table,
        expected: want,
        actual: counts[table as keyof typeof EXPECTED],
      }));

    return {
      ok: mismatches.length === 0,
      dbPath: DB_PATH,
      counts,
      mismatches,
      checkedAt: new Date(),
    };
  }),
});
