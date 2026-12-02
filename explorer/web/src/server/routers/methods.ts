/**
 * methods.summary — everything one homepage tab needs, for one method.
 *
 * Aggregates across that method's seeds at the 50/50 split: AUC per model as a
 * mean with its range, tests saved per chain, and the per-stage 2x2 grids.
 */
import { and, asc, eq } from "drizzle-orm";
import { z } from "zod";

import { experiments, models, predictions } from "@/db/schema";
import {
  averageGrids,
  gridFor,
  hierarchyStages,
  spread,
  testsSaved,
  type PredictionRow,
} from "@/lib/hierarchy";
import { METHOD_COPY, METHODS } from "@/lib/methods";
import { HEADLINE_MODEL, MODEL_ORDER, type HierarchyName } from "@/lib/models";
import { publicProcedure, router } from "@/server/trpc";

/** The homepage is the 50/50 split throughout; other splits live in /experiments. */
const HOME_SPLIT = "50/50";

const HIERARCHIES: HierarchyName[] = ["modality", "fusion"];

export const methodsRouter = router({
  summary: publicProcedure
    .input(z.object({ method: z.enum(METHODS) }))
    .query(({ ctx, input }) => {
      const variants = ctx.db
        .select({ id: experiments.id, seed: experiments.seed, testN: experiments.testN })
        .from(experiments)
        .where(
          and(eq(experiments.method, input.method), eq(experiments.trainSplit, HOME_SPLIT)),
        )
        .orderBy(asc(experiments.seed))
        .all();

      if (variants.length === 0) {
        return { copy: METHOD_COPY[input.method], variants: [], auc: [], hierarchies: [] };
      }

      const ids = variants.map((v) => v.id);

      // --- AUC per model, one value per seed -------------------------------
      const aucRows = ctx.db
        .select({
          experimentId: models.experimentId,
          name: models.name,
          rocAuc: models.rocAuc,
        })
        .from(models)
        .all()
        .filter((r) => ids.includes(r.experimentId));

      const auc = MODEL_ORDER.map((name) => {
        const values = aucRows
          .filter((r) => r.name === name && r.rocAuc !== null)
          .map((r) => r.rocAuc as number);
        return {
          name,
          isHeadline: name === HEADLINE_MODEL,
          ...spread(values),
          values,
        };
      });

      // --- Grids and tests saved, per variant then aggregated --------------
      const rowsByVariant = new Map<number, PredictionRow[]>();
      for (const id of ids) {
        rowsByVariant.set(
          id,
          ctx.db
            .select({
              rid: predictions.rid,
              model: predictions.model,
              band: predictions.band,
              correct: predictions.correct,
              gold: predictions.gold,
            })
            .from(predictions)
            .where(eq(predictions.experimentId, id))
            .all(),
        );
      }

      const hierarchies = HIERARCHIES.map((hierarchy) => {
        const perVariant = variants.map((variant) => {
          const rows = rowsByVariant.get(variant.id) ?? [];
          const stages = hierarchyStages(rows, hierarchy);
          return {
            variant,
            stages,
            saved: testsSaved(stages, variant.testN ?? 0),
          };
        });

        const stageCount = perVariant[0]?.stages.length ?? 0;

        return {
          hierarchy,
          stages: Array.from({ length: stageCount }, (_, index) => {
            const atIndex = perVariant.map((v) => v.stages[index]);
            return {
              hop: atIndex[0].hop,
              model: atIndex[0].model,
              incoming: spread(atIndex.map((s) => s.incomingN)),
              grid: averageGrids(atIndex.map((s) => s.grid)),
            };
          }),
          /**
           * `max` here is spread()'s highest *observed* value. The ceiling —
           * every subject decided at hop 1 — is deliberately named `ceiling`:
           * calling it `max` let it overwrite the observed maximum, which put
           * the ceiling into the seed range on screen.
           */
          testsSaved: {
            ...spread(perVariant.map((v) => v.saved.saved)),
            ceiling: perVariant[0].saved.max,
          },
          /** Confident-but-wrong, summed over the chain — the cost of saving those tests. */
          confidentlyWrong: spread(
            perVariant.map((v) =>
              v.stages.reduce((n, s) => n + s.grid.confidentIncorrect.total, 0),
            ),
          ),
        };
      });

      // --- Each model used alone, for contrast with its place in the chain --
      const standalone = MODEL_ORDER.map((name) => ({
        name,
        grid: averageGrids(
          variants.map((variant) =>
            gridFor((rowsByVariant.get(variant.id) ?? []).filter((r) => r.model === name)),
          ),
        ),
      }));

      return {
        copy: METHOD_COPY[input.method],
        split: HOME_SPLIT,
        variants,
        auc,
        hierarchies,
        standalone,
      };
    }),
});
