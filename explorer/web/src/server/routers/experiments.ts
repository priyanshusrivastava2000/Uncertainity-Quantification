/**
 * experiments.list / experiments.get (PLAN.md §6).
 */
import { asc, eq } from "drizzle-orm";
import { z } from "zod";

import { calibration, experiments, models } from "@/db/schema";
import { byModelOrder, HEADLINE_MODEL } from "@/lib/models";
import { publicProcedure, router } from "@/server/trpc";

export const experimentsRouter = router({
  /** The 15 variants, with the headline AUC and the best model per variant. */
  list: publicProcedure.query(({ ctx }) => {
    const rows = ctx.db
      .select({
        id: experiments.id,
        slug: experiments.slug,
        method: experiments.method,
        trainSplit: experiments.trainSplit,
        seed: experiments.seed,
        testN: experiments.testN,
      })
      .from(experiments)
      .orderBy(asc(experiments.id))
      .all();

    const aucRows = ctx.db
      .select({
        experimentId: models.experimentId,
        name: models.name,
        rocAuc: models.rocAuc,
      })
      .from(models)
      .all();

    const byExperiment = new Map<number, { name: string; rocAuc: number | null }[]>();
    for (const row of aucRows) {
      const list = byExperiment.get(row.experimentId) ?? [];
      list.push({ name: row.name, rocAuc: row.rocAuc });
      byExperiment.set(row.experimentId, list);
    }

    return rows.map((row) => {
      const theseModels = byExperiment.get(row.id) ?? [];
      const headline =
        theseModels.find((m) => m.name === HEADLINE_MODEL)?.rocAuc ?? null;
      const best = theseModels
        .filter((m): m is { name: string; rocAuc: number } => m.rocAuc !== null)
        .reduce<{ name: string; rocAuc: number } | null>(
          (acc, m) => (acc === null || m.rocAuc > acc.rocAuc ? m : acc),
          null,
        );
      return {
        ...row,
        headlineAuc: headline,
        bestModel: best?.name ?? null,
        bestAuc: best?.rocAuc ?? null,
      };
    });
  }),

  /** One experiment: its five models, plus calibration rows where present. */
  get: publicProcedure.input(z.object({ id: z.number().int() })).query(({ ctx, input }) => {
    const experiment = ctx.db
      .select()
      .from(experiments)
      .where(eq(experiments.id, input.id))
      .get();

    if (!experiment) return null;

    const modelRows = byModelOrder(
      ctx.db.select().from(models).where(eq(models.experimentId, input.id)).all(),
    );

    const calibrationRows = ctx.db
      .select()
      .from(calibration)
      .where(eq(calibration.experimentId, input.id))
      .all();

    /** Neighbours for the detail page's prev/next links. */
    const ids = ctx.db
      .select({ id: experiments.id })
      .from(experiments)
      .orderBy(asc(experiments.id))
      .all()
      .map((r) => r.id);
    const at = ids.indexOf(input.id);

    return {
      experiment,
      models: modelRows,
      calibration: calibrationRows,
      prevId: at > 0 ? ids[at - 1] : null,
      nextId: at >= 0 && at < ids.length - 1 ? ids[at + 1] : null,
    };
  }),
});
