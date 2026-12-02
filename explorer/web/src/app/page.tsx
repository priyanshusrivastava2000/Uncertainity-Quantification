/**
 * Home — the three experiments, one per tab.
 *
 * Each tab describes what that experiment was and shows its results at the
 * 50/50 split: AUC per model, tests saved by each hand-off chain, and the
 * per-stage confidence grids. The 15-variant index lives at /experiments.
 */
import { Suspense } from "react";

import Link from "next/link";
import { connection } from "next/server";

import { AucBlock } from "@/components/AucBlock";
import { ConfidenceGrid, ConfidenceGridLegend } from "@/components/ConfidenceGrid";
import { MethodTabs } from "@/components/MethodTabs";
import { TestsSaved } from "@/components/TestsSaved";
import { DatabaseMissingError } from "@/db/client";
import { isMethod, type MethodName } from "@/lib/methods";
import { HIERARCHY_LABEL, type HierarchyName } from "@/lib/models";
import { serverCaller } from "@/server/caller";

type SearchParams = Promise<Record<string, string | string[] | undefined>>;

export default function Home({ searchParams }: { searchParams: SearchParams }) {
  return (
    <main className="mx-auto max-w-5xl px-6 py-14">
      <header className="mb-8 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">ADNI Explorer</h1>
          <p className="mt-2 max-w-2xl text-sm text-neutral-500 dark:text-neutral-400">
            Three experiments on the same 50/50 train/test split, each repeated across seeds
            to show how much the result moves on randomness alone.
          </p>
        </div>
        <Link
          href="/experiments"
          className="text-xs text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
        >
          All 15 variants →
        </Link>
      </header>

      <Suspense fallback={<p className="text-sm text-neutral-500 dark:text-neutral-400">Loading&hellip;</p>}>
        <Tab searchParams={searchParams} />
      </Suspense>
    </main>
  );
}

async function Tab({ searchParams }: { searchParams: SearchParams }) {
  const params = await searchParams;
  const raw = Array.isArray(params.method) ? params.method[0] : params.method;
  const method: MethodName = isMethod(raw) ? raw : "baseline";

  await connection();

  let summary;
  try {
    summary = await serverCaller().methods.summary({ method });
  } catch (error) {
    if (error instanceof DatabaseMissingError) {
      return (
        <>
          <MethodTabs active={method} />
          <section className="mt-8 rounded-lg border border-amber-300 bg-amber-50 p-5 dark:border-amber-900 dark:bg-amber-950/40">
            <h2 className="text-sm font-semibold text-amber-900 dark:text-amber-200">
              No database yet
            </h2>
            <pre className="mt-2 overflow-x-auto text-xs leading-relaxed text-amber-900/80 dark:text-amber-200/80">
              {error.message}
            </pre>
          </section>
        </>
      );
    }
    throw error;
  }

  const seeds = summary.variants.length;

  return (
    <>
      <MethodTabs active={method} />

      <section className="mt-8 max-w-3xl">
        <p className="text-sm leading-relaxed text-neutral-700 dark:text-neutral-400">
          {summary.copy.blurb}
        </p>
        {summary.copy.note && (
          <p className="mt-2 text-xs leading-relaxed text-neutral-500 dark:text-neutral-400">
            {summary.copy.note}
          </p>
        )}
        <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
          {seeds === 1
            ? `1 run · seed ${summary.variants[0]?.seed}`
            : `${seeds} runs · seeds ${summary.variants[0]?.seed}–${summary.variants[seeds - 1]?.seed}`}{" "}
          · {summary.variants[0]?.testN} test subjects · {summary.split} split
        </p>
      </section>

      <Block title="Discrimination">
        <AucBlock rows={summary.auc} />
      </Block>

      <Block
        title="Tests saved by the hand-off"
        note="A subject the chain decides at the first stage skips both downstream tests; one decided at the second skips one."
      >
        <TestsSaved
          rows={summary.hierarchies.map((h) => ({
            hierarchy: h.hierarchy,
            label: HIERARCHY_LABEL[h.hierarchy as HierarchyName],
            saved: h.testsSaved,
            confidentlyWrong: h.confidentlyWrong,
          }))}
        />
      </Block>

      {summary.hierarchies.map((h) => (
        <Block
          key={h.hierarchy}
          title={HIERARCHY_LABEL[h.hierarchy as HierarchyName]}
          note={h.stages.map((s) => s.model).join(" → ")}
        >
          <ConfidenceGridLegend />
          <div className="mt-5 grid gap-x-8 gap-y-6 sm:grid-cols-3">
            {h.stages.map((stage) => (
              <div key={stage.hop}>
                <h4 className="text-xs font-semibold text-neutral-700 dark:text-neutral-400">
                  Hop {stage.hop}: {stage.model}
                </h4>
                <p className="mt-0.5 mb-3 text-xs text-neutral-500 dark:text-neutral-400">
                  {Number.isInteger(stage.incoming.mean)
                    ? stage.incoming.mean
                    : stage.incoming.mean.toFixed(1)}{" "}
                  arriving
                </p>
                <ConfidenceGrid
                  grid={stage.grid}
                  incoming={stage.incoming.mean}
                  seeds={seeds}
                />
              </div>
            ))}
          </div>
        </Block>
      ))}
    </>
  );
}

function Block({
  title,
  note,
  children,
}: {
  title: string;
  note?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mt-12">
      <h2 className="text-sm font-semibold">{title}</h2>
      {note && (
        <p className="mt-1 max-w-2xl text-xs leading-snug text-neutral-500 dark:text-neutral-400">
          {note}
        </p>
      )}
      <div className="mt-4">{children}</div>
    </section>
  );
}
