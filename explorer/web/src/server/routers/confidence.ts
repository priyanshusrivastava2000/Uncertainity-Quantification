/**
 * confidence.bands (PLAN.md §6) — a SQL GROUP BY, never a stored count table.
 *
 * This is the aggregate the pipeline also writes as confidence_counts.csv.
 * PLAN.md §4.1 deliberately does not load that file: deriving the counts from
 * the rows they describe removes any possibility of the two disagreeing, and
 * the loader's §5.2 gate already proved the derivation reproduces the CSV
 * exactly for all 15 variants.
 */
import { eq, sql } from "drizzle-orm";
import { z } from "zod";

import { predictions, routing } from "@/db/schema";
import { byModelOrder } from "@/lib/models";
import { publicProcedure, router } from "@/server/trpc";

export type BandCell = {
  band: string;
  outcome: "correct" | "incorrect";
  gold: string;
  n: number;
};

export const confidenceRouter = router({
  bands: publicProcedure
    .input(z.object({ id: z.number().int() }))
    .query(({ ctx, input }) => {
      const rows = ctx.db
        .select({
          model: predictions.model,
          band: predictions.band,
          correct: predictions.correct,
          gold: predictions.gold,
          n: sql<number>`COUNT(*)`.as("n"),
        })
        .from(predictions)
        .where(eq(predictions.experimentId, input.id))
        .groupBy(predictions.model, predictions.band, predictions.correct, predictions.gold)
        .all();

      const byModel = new Map<string, BandCell[]>();
      for (const row of rows) {
        const cells = byModel.get(row.model) ?? [];
        cells.push({
          band: row.band ?? "unknown",
          outcome: row.correct === 1 ? "correct" : "incorrect",
          gold: row.gold ?? "unknown",
          n: row.n,
        });
        byModel.set(row.model, cells);
      }

      const models = byModelOrder(
        [...byModel.entries()].map(([name, cells]) => {
          const sum = (band: string, outcome: "correct" | "incorrect") =>
            cells
              .filter((c) => c.band === band && c.outcome === outcome)
              .reduce((n, c) => n + c.n, 0);

          const confidentCorrect = sum("confident", "correct");
          const confidentIncorrect = sum("confident", "incorrect");
          const confident = confidentCorrect + confidentIncorrect;

          return {
            name,
            cells,
            confidentCorrect,
            confidentIncorrect,
            underconfidentCorrect: sum("underconfident", "correct"),
            underconfidentIncorrect: sum("underconfident", "incorrect"),
            confident,
            /**
             * The number the hierarchy actually rests on: when this model says
             * "confident", how often is it right?
             */
            confidentAccuracy: confident === 0 ? null : confidentCorrect / confident,
          };
        }),
      );

      return { models };
    }),

  /** Where each subject was decided, per hierarchy — the routing view of the same run. */
  routing: publicProcedure
    .input(z.object({ id: z.number().int() }))
    .query(({ ctx, input }) => {
      const rows = ctx.db
        .select({
          hierarchy: routing.hierarchy,
          hop: routing.decidedAtHop,
          decidedBy: routing.decidedBy,
          finalCorrect: routing.finalCorrect,
          n: sql<number>`COUNT(*)`.as("n"),
        })
        .from(routing)
        .where(eq(routing.experimentId, input.id))
        .groupBy(routing.hierarchy, routing.decidedAtHop, routing.decidedBy, routing.finalCorrect)
        .all();

      return (["modality", "fusion"] as const).map((hierarchy) => {
        const these = rows.filter((r) => r.hierarchy === hierarchy);
        const hops = [...new Set(these.map((r) => r.hop))].sort((a, b) => (a ?? 0) - (b ?? 0));
        return {
          hierarchy,
          hops: hops.map((hop) => {
            const atHop = these.filter((r) => r.hop === hop);
            const correct = atHop
              .filter((r) => r.finalCorrect === 1)
              .reduce((n, r) => n + r.n, 0);
            const total = atHop.reduce((n, r) => n + r.n, 0);
            return {
              hop: hop ?? 0,
              decidedBy: atHop[0]?.decidedBy ?? "—",
              correct,
              incorrect: total - correct,
              total,
            };
          }),
        };
      });
    }),
});
