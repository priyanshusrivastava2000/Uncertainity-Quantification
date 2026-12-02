import { router } from "@/server/trpc";

import { healthRouter } from "./health";

/**
 * The root router. §6's procedures (experiments, roc, confidence, compare,
 * subjects) are added here as each slice lands.
 */
export const appRouter = router({
  health: healthRouter,
});

export type AppRouter = typeof appRouter;
