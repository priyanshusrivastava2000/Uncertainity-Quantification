/**
 * Step-3 landing page: proves the Next.js -> tRPC -> Drizzle -> SQLite path
 * works end to end. Replaced by the experiments grid in step 4 (PLAN.md §7).
 */
import { Suspense } from "react";

import { connection } from "next/server";

import { DatabaseMissingError } from "@/db/client";
import { serverCaller } from "@/server/caller";

type Health = Awaited<ReturnType<ReturnType<typeof serverCaller>["health"]["check"]>>;

async function readHealth(): Promise<
  { kind: "ok"; health: Health } | { kind: "error"; message: string }
> {
  // Cache Components is on (next.config.ts), so reading the database is
  // explicitly dynamic IO: it must never be prerendered into a stale page.
  await connection();
  try {
    return { kind: "ok", health: await serverCaller().health.check() };
  } catch (error) {
    if (error instanceof DatabaseMissingError) {
      return { kind: "error", message: error.message };
    }
    throw error;
  }
}

export default function Home() {
  return (
    <main className="mx-auto max-w-3xl px-6 py-16">
      <h1 className="text-2xl font-semibold tracking-tight">ADNI Explorer</h1>
      <p className="mt-2 text-sm text-neutral-500 dark:text-neutral-400">
        15 experiment variants from this repository&rsquo;s{" "}
        <code className="rounded bg-neutral-100 px-1 py-0.5 text-xs dark:bg-neutral-800">
          outputs/
        </code>{" "}
        tree.
      </p>

      <Suspense
        fallback={
          <p className="mt-10 text-sm text-neutral-400">Reading the database&hellip;</p>
        }
      >
        <HealthPanel />
      </Suspense>
    </main>
  );
}

async function HealthPanel() {
  const result = await readHealth();

  return (
    <>
      {result.kind === "error" ? (
        <section className="mt-10 rounded-lg border border-amber-300 bg-amber-50 p-5 dark:border-amber-900 dark:bg-amber-950/40">
          <h2 className="text-sm font-semibold text-amber-900 dark:text-amber-200">
            No database yet
          </h2>
          <pre className="mt-2 overflow-x-auto text-xs leading-relaxed text-amber-900/80 dark:text-amber-200/80">
            {result.message}
          </pre>
        </section>
      ) : (
        <section className="mt-10">
          <div className="flex items-baseline gap-3">
            <h2 className="text-sm font-semibold">Database</h2>
            <span
              className={
                result.health.ok
                  ? "rounded-full bg-emerald-100 px-2 py-0.5 text-xs font-medium text-emerald-800 dark:bg-emerald-950 dark:text-emerald-300"
                  : "rounded-full bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-900 dark:bg-amber-950 dark:text-amber-300"
              }
            >
              {result.health.ok ? "matches the loader gate" : "row counts differ"}
            </span>
          </div>

          <table className="mt-4 w-full text-sm">
            <thead>
              <tr className="border-b border-neutral-200 text-left text-xs uppercase tracking-wide text-neutral-500 dark:border-neutral-800">
                <th className="py-2 font-medium">Table</th>
                <th className="py-2 text-right font-medium">Rows</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(result.health.counts).map(([table, n]) => (
                <tr
                  key={table}
                  className="border-b border-neutral-100 dark:border-neutral-900"
                >
                  <td className="py-2 font-mono text-xs">{table}</td>
                  <td className="py-2 text-right tabular-nums">{n.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {result.health.mismatches.length > 0 && (
            <ul className="mt-4 space-y-1 text-xs text-amber-800 dark:text-amber-300">
              {result.health.mismatches.map((m) => (
                <li key={m.table}>
                  <code>{m.table}</code>: expected {m.expected.toLocaleString()}, found{" "}
                  {m.actual.toLocaleString()}
                </li>
              ))}
            </ul>
          )}

          <p className="mt-6 text-xs text-neutral-400 dark:text-neutral-500">
            Next: the experiments grid (step 4).
          </p>
        </section>
      )}
    </>
  );
}
