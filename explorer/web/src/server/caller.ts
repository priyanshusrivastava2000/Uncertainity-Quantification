/**
 * Direct server-side caller.
 *
 * Server Components invoke procedures in-process — no HTTP round trip to the
 * app's own route handler (PLAN.md §7.2: the grid and detail pages fetch on the
 * server).
 */
import { appRouter } from "@/server/routers/_app";
import { createCallerFactory, createContext } from "@/server/trpc";

export const createCaller = createCallerFactory(appRouter);

export function serverCaller() {
  return createCaller(createContext());
}
