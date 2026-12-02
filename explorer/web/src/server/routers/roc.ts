/**
 * roc.byExperiment (PLAN.md §6) — curves derived from predictions.
 *
 * See src/lib/roc.ts for why these are derived rather than read from
 * `roc_points`. Each curve reports whether its derived AUC agrees with the
 * `roc_auc` scikit-learn computed, so a disagreement surfaces in the UI instead
 * of quietly drawing a wrong curve.
 */
import { asc, eq } from "drizzle-orm";
import { z } from "zod";

import { models, predictions, rocPoints } from "@/db/schema";
import { rocCurve, simplifyCurve } from "@/lib/roc";
import { byModelOrder } from "@/lib/models";
import { publicProcedure, router } from "@/server/trpc";

/** 4dp is what model_results.csv stores, so that is the tightest fair comparison. */
const AUC_TOLERANCE = 5e-5;

export const rocRouter = router({
  byExperiment: publicProcedure
    .input(z.object({ id: z.number().int() }))
    .query(({ ctx, input }) => {
      const rows = ctx.db
        .select({
          model: predictions.model,
          p: predictions.pConverter,
          y: predictions.y,
        })
        .from(predictions)
        .where(eq(predictions.experimentId, input.id))
        .orderBy(asc(predictions.model))
        .all();

      const storedAuc = new Map(
        ctx.db
          .select({ name: models.name, rocAuc: models.rocAuc })
          .from(models)
          .where(eq(models.experimentId, input.id))
          .all()
          .map((r) => [r.name, r.rocAuc] as const),
      );

      /** Whether this variant also ships pipeline-computed curve points. */
      const storedPointCount = ctx.db
        .select({ model: rocPoints.model })
        .from(rocPoints)
        .where(eq(rocPoints.experimentId, input.id))
        .all().length;

      const grouped = new Map<string, { p: number; y: number }[]>();
      for (const row of rows) {
        if (row.p === null || row.y === null) continue;
        const list = grouped.get(row.model) ?? [];
        list.push({ p: row.p, y: row.y });
        grouped.set(row.model, list);
      }

      const curves = byModelOrder(
        [...grouped.entries()].map(([name, subjects]) => {
          const curve = rocCurve(subjects);
          const stored = storedAuc.get(name) ?? null;
          return {
            name,
            points: simplifyCurve(curve.points),
            auc: curve.auc,
            storedAuc: stored,
            aucMatchesStored:
              stored === null
                ? null
                : Math.abs(Number(curve.auc.toFixed(4)) - stored) <= AUC_TOLERANCE,
            positives: curve.positives,
            negatives: curve.negatives,
          };
        }),
      );

      return {
        curves,
        derived: true,
        hasStoredPoints: storedPointCount > 0,
        allMatchStored: curves.every((c) => c.aucMatchesStored !== false),
      };
    }),
});
