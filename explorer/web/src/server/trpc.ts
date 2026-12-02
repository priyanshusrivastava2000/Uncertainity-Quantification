/**
 * tRPC initialisation. There is no separate API service: the router runs inside
 * Next.js route handlers, and Server Components call it directly (PLAN.md §6).
 */
import { initTRPC } from "@trpc/server";
import superjson from "superjson";

import { getDb } from "@/db/client";

export function createContext() {
  return { db: getDb() };
}

export type Context = ReturnType<typeof createContext>;

const t = initTRPC.context<Context>().create({
  transformer: superjson,
  errorFormatter({ shape, error }) {
    return {
      ...shape,
      data: {
        ...shape.data,
        // Surface the "run the loader" guidance rather than a bare 500.
        databaseMissing: error.cause?.name === "DatabaseMissingError",
      },
    };
  },
});

export const router = t.router;
export const publicProcedure = t.procedure;
export const createCallerFactory = t.createCallerFactory;
