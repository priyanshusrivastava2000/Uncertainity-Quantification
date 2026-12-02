"use client";

/**
 * ROC overlay — five models on one pair of axes.
 *
 * One axis, five series, a legend plus direct end-labels so identity is never
 * colour alone, and a crosshair tooltip. The chance diagonal is recessive
 * reference chrome, not a sixth series.
 */
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { INK, seriesColor } from "@/components/viz/theme";

export type RocCurve = {
  name: string;
  points: { fpr: number; tpr: number; threshold: number }[];
  auc: number;
  storedAuc: number | null;
  aucMatchesStored: boolean | null;
};

/**
 * Recharts draws one <Line> per series off a shared x domain, so the five
 * curves — which have different FPR values — are merged onto a union of x
 * positions, each series keyed by its own model name.
 */
function toChartRows(curves: RocCurve[]) {
  const xs = [...new Set(curves.flatMap((c) => c.points.map((p) => p.fpr)))].sort(
    (a, b) => a - b,
  );
  return xs.map((fpr) => {
    const row: Record<string, number> = { fpr };
    for (const curve of curves) {
      // Step function: the TPR in force at this FPR is the last point at or
      // before it. Interpolating would invent operating points.
      let tpr: number | undefined;
      for (const p of curve.points) {
        if (p.fpr <= fpr) tpr = p.tpr;
        else break;
      }
      if (tpr !== undefined) row[curve.name] = tpr;
    }
    return row;
  });
}

const pct = (v: number) => `${Math.round(v * 100)}%`;

export function RocChart({ curves }: { curves: RocCurve[] }) {
  const rows = toChartRows(curves);

  return (
    <div className="viz-root">
      <div className="h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 28, left: 8 }}>
            <CartesianGrid stroke={INK.grid} strokeDasharray="0" vertical={false} />
            <XAxis
              dataKey="fpr"
              type="number"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={pct}
              stroke={INK.axis}
              tick={{ fill: INK.muted, fontSize: 11 }}
              tickLine={false}
              label={{
                value: "False positive rate",
                position: "insideBottom",
                offset: -16,
                fill: INK.secondary,
                fontSize: 11,
              }}
            />
            <YAxis
              type="number"
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={pct}
              stroke={INK.axis}
              tick={{ fill: INK.muted, fontSize: 11 }}
              tickLine={false}
              width={44}
              label={{
                value: "True positive rate",
                angle: -90,
                position: "insideLeft",
                fill: INK.secondary,
                fontSize: 11,
                style: { textAnchor: "middle" },
              }}
            />
            {/* Chance line: reference chrome, deliberately recessive. */}
            <ReferenceLine
              segment={[
                { x: 0, y: 0 },
                { x: 1, y: 1 },
              ]}
              stroke={INK.axis}
              strokeDasharray="4 4"
            />
            <Tooltip
              cursor={{ stroke: INK.axis, strokeWidth: 1 }}
              contentStyle={{
                background: INK.surface,
                border: "1px solid var(--gridline)",
                borderRadius: 8,
                fontSize: 12,
                color: INK.primary,
              }}
              labelFormatter={(v) => `FPR ${pct(Number(v))}`}
              formatter={(value, name) => [pct(Number(value)), String(name)]}
            />
            {curves.map((curve) => (
              <Line
                key={curve.name}
                type="stepAfter"
                dataKey={curve.name}
                stroke={seriesColor(curve.name)}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: INK.surface }}
                isAnimationActive={false}
                connectNulls
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Legend with AUC — identity carried by label as well as hue. */}
      <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-2">
        {curves.map((curve) => (
          <li key={curve.name} className="flex items-center gap-2 text-xs">
            <span
              aria-hidden
              className="inline-block h-0.5 w-4 rounded-full"
              style={{ background: seriesColor(curve.name) }}
            />
            <span className="text-neutral-700 dark:text-neutral-300">{curve.name}</span>
            <span className="tabular-nums text-neutral-500 dark:text-neutral-400">
              {curve.auc.toFixed(3)}
            </span>
            {curve.aucMatchesStored === false && (
              <span
                className="text-amber-700 dark:text-amber-400"
                title={`Derived ${curve.auc.toFixed(4)} but the pipeline recorded ${curve.storedAuc}`}
              >
                ≠ pipeline
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
