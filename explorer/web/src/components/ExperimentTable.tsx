/**
 * The experiments grid — 15 variants, sortable, click through to detail.
 *
 * A Server Component (PLAN.md §7.2). Sorting is driven by the URL rather than
 * client state, so a sorted view is linkable and the page stays server-rendered.
 */
import Link from "next/link";

export type ExperimentRow = {
  id: number;
  slug: string;
  method: "baseline" | "corrected" | "calibrated";
  trainSplit: string;
  seed: number;
  testN: number | null;
  headlineAuc: number | null;
  bestModel: string | null;
  bestAuc: number | null;
};

export const SORT_KEYS = ["method", "split", "seed", "auc"] as const;
export type SortKey = (typeof SORT_KEYS)[number];

export function sortExperiments(
  rows: ExperimentRow[],
  key: SortKey,
  dir: "asc" | "desc",
): ExperimentRow[] {
  const sign = dir === "asc" ? 1 : -1;
  const value = (r: ExperimentRow) => {
    switch (key) {
      case "method":
        return r.method;
      case "split":
        return r.trainSplit;
      case "seed":
        return r.seed;
      case "auc":
        return r.headlineAuc ?? -1;
    }
  };
  return [...rows].sort((a, b) => {
    const va = value(a);
    const vb = value(b);
    if (va === vb) return a.id - b.id;
    return (va < vb ? -1 : 1) * sign;
  });
}

const METHOD_STYLE: Record<ExperimentRow["method"], string> = {
  baseline: "bg-neutral-100 text-neutral-700 dark:bg-neutral-800 dark:text-neutral-400",
  corrected: "bg-blue-100 text-blue-800 dark:bg-blue-950 dark:text-blue-300",
  calibrated: "bg-violet-100 text-violet-800 dark:bg-violet-950 dark:text-violet-300",
};

function SortHeader({
  label,
  sortKey,
  active,
  dir,
  basePath,
  align = "left",
}: {
  label: string;
  sortKey: SortKey;
  active: SortKey;
  dir: "asc" | "desc";
  /** The route this table is rendered on, so sort links stay on it. */
  basePath: string;
  align?: "left" | "right";
}) {
  const isActive = active === sortKey;
  const nextDir = isActive && dir === "asc" ? "desc" : "asc";
  return (
    <th className={`py-2 font-medium ${align === "right" ? "text-right" : "text-left"}`}>
      <Link
        href={`${basePath}?sort=${sortKey}&dir=${nextDir}`}
        className="inline-flex items-center gap-1 hover:text-neutral-900 dark:hover:text-neutral-100"
        aria-sort={isActive ? (dir === "asc" ? "ascending" : "descending") : "none"}
      >
        {label}
        <span aria-hidden className={isActive ? "opacity-100" : "opacity-0"}>
          {dir === "asc" ? "↑" : "↓"}
        </span>
      </Link>
    </th>
  );
}

export function ExperimentTable({
  rows,
  sort,
  dir,
  basePath = "/experiments",
}: {
  rows: ExperimentRow[];
  sort: SortKey;
  dir: "asc" | "desc";
  basePath?: string;
}) {
  const sorted = sortExperiments(rows, sort, dir);
  const bestAuc = Math.max(...rows.map((r) => r.headlineAuc ?? 0));

  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="border-b border-neutral-200 text-[11px] uppercase tracking-wide text-neutral-500 dark:text-neutral-400 dark:border-neutral-800">
          <SortHeader label="Method" sortKey="method" active={sort} dir={dir} basePath={basePath} />
          <SortHeader label="Split" sortKey="split" active={sort} dir={dir} basePath={basePath} />
          <SortHeader label="Seed" sortKey="seed" active={sort} dir={dir} basePath={basePath} />
          <th className="py-2 text-right font-medium">Test n</th>
          <SortHeader label="AUC (full)" sortKey="auc" active={sort} dir={dir} basePath={basePath} align="right" />
          <th className="py-2 text-right font-medium">Best model</th>
        </tr>
      </thead>
      <tbody>
        {sorted.map((row) => (
          <tr
            key={row.id}
            className="group border-b border-neutral-100 hover:bg-neutral-50 dark:border-neutral-900 dark:hover:bg-neutral-900/60"
          >
            <td className="py-2">
              <Link href={`/experiments/${row.id}`} className="flex items-center gap-2">
                <span
                  className={`rounded-full px-2 py-0.5 text-xs font-medium ${METHOD_STYLE[row.method]}`}
                >
                  {row.method}
                </span>
              </Link>
            </td>
            <td className="py-2 tabular-nums text-neutral-600 dark:text-neutral-400">
              <Link href={`/experiments/${row.id}`} className="block">
                {row.trainSplit}
              </Link>
            </td>
            <td className="py-2 tabular-nums text-neutral-600 dark:text-neutral-400">
              <Link href={`/experiments/${row.id}`} className="block">
                {row.seed}
              </Link>
            </td>
            <td className="py-2 text-right tabular-nums text-neutral-600 dark:text-neutral-400">
              <Link href={`/experiments/${row.id}`} className="block">
                {row.testN ?? "—"}
              </Link>
            </td>
            <td className="py-2 text-right tabular-nums">
              <Link href={`/experiments/${row.id}`} className="block">
                {row.headlineAuc === null ? (
                  "—"
                ) : (
                  <span
                    className={
                      row.headlineAuc === bestAuc
                        ? "font-semibold text-neutral-900 dark:text-neutral-50"
                        : ""
                    }
                  >
                    {row.headlineAuc.toFixed(4)}
                  </span>
                )}
              </Link>
            </td>
            <td className="py-2 text-right text-xs text-neutral-500 dark:text-neutral-400">
              <Link href={`/experiments/${row.id}`} className="block">
                {row.bestModel ?? "—"}
                {row.bestAuc !== null && (
                  <span className="ml-1 tabular-nums">{row.bestAuc.toFixed(3)}</span>
                )}
              </Link>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
