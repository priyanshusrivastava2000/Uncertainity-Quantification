/**
 * /experiments — the index of all 15 variants.
 *
 * This is the table that used to be the homepage. Home now describes the three
 * experiments; this is where you come to find one specific run, including the
 * 60/40 and 70/30 splits that the homepage's 50/50 view leaves out.
 */
import { Suspense } from "react";

import Link from "next/link";
import { connection } from "next/server";

import { ExperimentTable, SORT_KEYS, type SortKey } from "@/components/ExperimentTable";
import { DatabaseMissingError } from "@/db/client";
import { serverCaller } from "@/server/caller";

type SearchParams = Promise<Record<string, string | string[] | undefined>>;

function parseSort(params: Record<string, string | string[] | undefined>) {
  const raw = Array.isArray(params.sort) ? params.sort[0] : params.sort;
  const sort: SortKey = (SORT_KEYS as readonly string[]).includes(raw ?? "")
    ? (raw as SortKey)
    : "auc";
  const rawDir = Array.isArray(params.dir) ? params.dir[0] : params.dir;
  const dir: "asc" | "desc" = rawDir === "asc" ? "asc" : "desc";
  return { sort, dir };
}

export default function ExperimentsPage({
  searchParams,
}: {
  searchParams: SearchParams;
}) {
  return (
    <main className="mx-auto max-w-5xl px-6 py-14">
      <Link
        href="/"
        className="text-xs text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
      >
        ← Overview
      </Link>
      <header className="mt-4">
        <h1 className="text-2xl font-semibold tracking-tight">All experiments</h1>
        <p className="mt-2 max-w-2xl text-sm text-neutral-500 dark:text-neutral-400">
          Every variant across the three methods, three train/test splits and six seeds.{" "}
          <span className="text-neutral-500 dark:text-neutral-400">AUC (full)</span> is the
          MMSE+MRI+CSF model — the one every variant trains.
        </p>
      </header>

      <Suspense
        fallback={<p className="mt-10 text-sm text-neutral-500 dark:text-neutral-400">Reading the database&hellip;</p>}
      >
        <Grid searchParams={searchParams} />
      </Suspense>
    </main>
  );
}

async function Grid({ searchParams }: { searchParams: SearchParams }) {
  const { sort, dir } = parseSort(await searchParams);
  await connection();

  let rows;
  try {
    rows = await serverCaller().experiments.list();
  } catch (error) {
    if (error instanceof DatabaseMissingError) {
      return (
        <section className="mt-10 rounded-lg border border-amber-300 bg-amber-50 p-5 dark:border-amber-900 dark:bg-amber-950/40">
          <h2 className="text-sm font-semibold text-amber-900 dark:text-amber-200">
            No database yet
          </h2>
          <pre className="mt-2 overflow-x-auto text-xs leading-relaxed text-amber-900/80 dark:text-amber-200/80">
            {error.message}
          </pre>
        </section>
      );
    }
    throw error;
  }

  return (
    <section className="mt-10">
      <ExperimentTable rows={rows} sort={sort} dir={dir} />
      <p className="mt-4 text-xs text-neutral-500 dark:text-neutral-400">
        {rows.length} variants
      </p>
    </section>
  );
}
