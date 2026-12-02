/**
 * Experiment detail (PLAN.md §7): metrics table, ROC overlay, confidence bands,
 * routing, and the calibration panel where the variant has one.
 *
 * Server Component; the two charts are Client Components fed by props, so no
 * query code ships to the browser.
 */
import { Suspense } from "react";

import Link from "next/link";
import { connection } from "next/server";
import { notFound } from "next/navigation";

import { BandBreakdown } from "@/components/BandBreakdown";
import { CalibrationPanel } from "@/components/CalibrationPanel";
import { MetricsTable } from "@/components/MetricsTable";
import { RocChart } from "@/components/RocChart";
import { serverCaller } from "@/server/caller";

type Params = Promise<{ id: string }>;

export default function ExperimentPage({ params }: { params: Params }) {
  return (
    <main className="mx-auto max-w-5xl px-6 py-14">
      {/* The index, not the overview: this label used to point at "/" from when
          the table was the homepage. */}
      <nav className="flex items-center gap-3 text-xs">
        <Link
          href="/experiments"
          className="text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
        >
          ← All experiments
        </Link>
        <span aria-hidden className="text-neutral-300 dark:text-neutral-700">
          ·
        </span>
        <Link
          href="/"
          className="text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
        >
          Overview
        </Link>
      </nav>
      <Suspense
        fallback={<p className="mt-12 text-sm text-neutral-500 dark:text-neutral-400">Loading&hellip;</p>}
      >
        <Detail params={params} />
      </Suspense>
    </main>
  );
}

/**
 * `params` is dynamic IO under Cache Components, so it is awaited inside the
 * Suspense boundary: the back-link shell prerenders, the detail streams in.
 */
async function Detail({ params }: { params: Params }) {
  const { id: rawId } = await params;
  const id = Number(rawId);
  if (!Number.isInteger(id)) notFound();

  await connection();

  const caller = serverCaller();
  const detail = await caller.experiments.get({ id });
  if (!detail) notFound();

  const [roc, bands, routing] = await Promise.all([
    caller.roc.byExperiment({ id }),
    caller.confidence.bands({ id }),
    caller.confidence.routing({ id }),
  ]);

  const { experiment, models, calibration, prevId, nextId } = detail;

  return (
    <>
      <header className="mt-4 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">{experiment.slug}</h1>
          <p className="mt-1 text-sm text-neutral-500 dark:text-neutral-400">
            {experiment.method} · {experiment.trainSplit} split · seed {experiment.seed} ·{" "}
            {experiment.testN} test subjects
          </p>
          <p className="mt-1 font-mono text-xs text-neutral-500 dark:text-neutral-400">
            outputs/{experiment.sourceDir}
          </p>
        </div>
        <nav className="flex gap-3 text-xs">
          {prevId !== null && (
            <Link
              href={`/experiments/${prevId}`}
              className="text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
            >
              ← previous
            </Link>
          )}
          {nextId !== null && (
            <Link
              href={`/experiments/${nextId}`}
              className="text-neutral-500 dark:text-neutral-400 underline underline-offset-2 hover:text-neutral-700 dark:hover:text-neutral-200"
            >
              next →
            </Link>
          )}
        </nav>
      </header>

      <Section title="Models">
        <MetricsTable models={models} />
      </Section>

      <Section
        title="ROC curves"
        note={
          roc.hasStoredPoints
            ? "Derived from per-subject predictions; this variant also ships pipeline curve points, and the AUCs agree."
            : "Derived from per-subject predictions — roc_all_models.csv is not written for this variant. Each AUC is checked against the pipeline's own figure."
        }
      >
        <RocChart curves={roc.curves} />
        {!roc.allMatchStored && (
          <p className="mt-3 text-xs text-amber-700 dark:text-amber-400">
            At least one derived AUC disagrees with the pipeline&rsquo;s recorded value.
          </p>
        )}
      </Section>

      <Section
        title="Confidence bands"
        note="Counted in SQL from the prediction rows, not read from confidence_counts.csv."
      >
        <BandBreakdown models={bands.models} />
      </Section>

      <Section title="Where subjects were decided">
        <div className="grid gap-8 sm:grid-cols-2">
          {routing.map((h) => (
            <div key={h.hierarchy}>
              <h4 className="text-xs font-semibold capitalize text-neutral-700 dark:text-neutral-400">
                {h.hierarchy} hierarchy
              </h4>
              <table className="mt-3 w-full text-sm">
                <thead>
                  <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
                    <th className="py-2 text-left font-medium">Hop</th>
                    <th className="py-2 text-left font-medium">Decided by</th>
                    <th className="py-2 text-right font-medium">Right</th>
                    <th className="py-2 text-right font-medium">Wrong</th>
                  </tr>
                </thead>
                <tbody>
                  {h.hops.map((hop) => (
                    <tr
                      key={hop.hop}
                      className="border-b border-neutral-100 dark:border-neutral-900"
                    >
                      <td className="py-2 tabular-nums">{hop.hop === 0 ? "—" : hop.hop}</td>
                      <td className="py-2 text-xs">
                        {hop.hop === 0 ? "never confident" : hop.decidedBy}
                      </td>
                      <td className="py-2 text-right tabular-nums">{hop.correct}</td>
                      <td className="py-2 text-right tabular-nums">{hop.incorrect}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      </Section>

      {calibration.length > 0 && (
        <Section title="Calibration">
          <CalibrationPanel rows={calibration} />
        </Section>
      )}
    </>
  );
}

function Section({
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
