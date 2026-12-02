import { router } from "@/server/trpc";

import { confidenceRouter } from "./confidence";
import { experimentsRouter } from "./experiments";
import { healthRouter } from "./health";
import { methodsRouter } from "./methods";
import { rocRouter } from "./roc";

/**
 * The root router. §6's remaining procedures (compare.diff, subjects.get) are
 * added here as each slice lands.
 */
export const appRouter = router({
  health: healthRouter,
  experiments: experimentsRouter,
  methods: methodsRouter,
  roc: rocRouter,
  confidence: confidenceRouter,
});

export type AppRouter = typeof appRouter;
