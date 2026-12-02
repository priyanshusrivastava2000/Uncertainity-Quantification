"use client";

/**
 * Confidence-band breakdown.
 *
 * The question this answers is the one the whole hierarchy rests on: *when a
 * model says "confident", how often is it right?* So the form is two small
 * multiples on a shared scale — confident and underconfident — each a stacked
 * bar of correct vs incorrect per model, with a 2px surface gap between
 * segments. Status colours carry the outcome and always ship with a label.
 */
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { INK, OUTCOME_COLOR } from "@/components/viz/theme";

export type BandModel = {
  name: string;
  confidentCorrect: number;
  confidentIncorrect: number;
  underconfidentCorrect: number;
  underconfidentIncorrect: number;
  confident: number;
  confidentAccuracy: number | null;
};

type Facet = { title: string; caption: string; correctKey: string; incorrectKey: string };

const FACETS: Facet[] = [
  {
    title: "Confident",
    caption: "Decided at this model — a wrong one here is never revisited",
    correctKey: "confidentCorrect",
    incorrectKey: "confidentIncorrect",
  },
  {
    title: "Underconfident",
    caption: "Handed on to the next model in the hierarchy",
    correctKey: "underconfidentCorrect",
    incorrectKey: "underconfidentIncorrect",
  },
];

function Facet({
  facet,
  models,
  max,
}: {
  facet: Facet;
  models: BandModel[];
  max: number;
}) {
  return (
    <div>
      <h4 className="text-xs font-semibold text-neutral-700 dark:text-neutral-400">
        {facet.title}
      </h4>
      <p className="mt-0.5 text-xs leading-snug text-neutral-500 dark:text-neutral-400">
        {facet.caption}
      </p>
      <div className="mt-3 h-56 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={models}
            layout="vertical"
            margin={{ top: 0, right: 12, bottom: 0, left: 0 }}
            barCategoryGap="28%"
          >
            <CartesianGrid stroke={INK.grid} horizontal={false} />
            <XAxis
              type="number"
              domain={[0, max]}
              stroke={INK.axis}
              tick={{ fill: INK.muted, fontSize: 11 }}
              tickLine={false}
            />
            <YAxis
              type="category"
              dataKey="name"
              width={104}
              stroke={INK.axis}
              tick={{ fill: INK.secondary, fontSize: 11 }}
              tickLine={false}
              axisLine={false}
            />
            <Tooltip
              cursor={{ fill: "var(--gridline)", fillOpacity: 0.4 }}
              contentStyle={{
                background: INK.surface,
                border: "1px solid var(--gridline)",
                borderRadius: 8,
                fontSize: 12,
                color: INK.primary,
              }}
              formatter={(value, name) => [
                `${value} subjects`,
                String(name) === facet.correctKey ? "Correct" : "Incorrect",
              ]}
            />
            <Bar
              dataKey={facet.correctKey}
              stackId="band"
              fill={OUTCOME_COLOR.correct}
              stroke={INK.surface}
              strokeWidth={2}
              isAnimationActive={false}
            />
            <Bar
              dataKey={facet.incorrectKey}
              stackId="band"
              fill={OUTCOME_COLOR.incorrect}
              stroke={INK.surface}
              strokeWidth={2}
              radius={[0, 4, 4, 0]}
              isAnimationActive={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export function BandBreakdown({ models }: { models: BandModel[] }) {
  // One shared scale across both facets, so the two are comparable by length.
  const max = Math.max(
    ...models.map((m) =>
      Math.max(
        m.confidentCorrect + m.confidentIncorrect,
        m.underconfidentCorrect + m.underconfidentIncorrect,
      ),
    ),
    1,
  );

  return (
    <div className="viz-root">
      <ul className="mb-4 flex flex-wrap gap-x-5 gap-y-2 text-xs">
        <li className="flex items-center gap-2">
          <span
            aria-hidden
            className="inline-block h-2.5 w-2.5 rounded-sm"
            style={{ background: OUTCOME_COLOR.correct }}
          />
          <span className="text-neutral-700 dark:text-neutral-400">Correct</span>
        </li>
        <li className="flex items-center gap-2">
          <span
            aria-hidden
            className="inline-block h-2.5 w-2.5 rounded-sm"
            style={{ background: OUTCOME_COLOR.incorrect }}
          />
          <span className="text-neutral-700 dark:text-neutral-400">Incorrect</span>
        </li>
      </ul>

      <div className="grid gap-8 sm:grid-cols-2">
        {FACETS.map((facet) => (
          <Facet key={facet.title} facet={facet} models={models} max={max} />
        ))}
      </div>

      {/* The table view: the full band x outcome breakdown, and the number that matters. */}
      <table className="mt-8 w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-200 text-left text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
            <th className="py-2 font-medium">Model</th>
            <th className="py-2 text-right font-medium">Confident</th>
            <th className="py-2 text-right font-medium">…of those, right</th>
            <th className="py-2 text-right font-medium">Confident &amp; wrong</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => (
            <tr key={m.name} className="border-b border-neutral-100 dark:border-neutral-900">
              <td className="py-2">{m.name}</td>
              <td className="py-2 text-right tabular-nums">{m.confident}</td>
              <td className="py-2 text-right tabular-nums">
                {m.confidentAccuracy === null
                  ? "—"
                  : `${(m.confidentAccuracy * 100).toFixed(1)}%`}
              </td>
              <td className="py-2 text-right tabular-nums">{m.confidentIncorrect}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
