/**
 * Tests saved by the hand-off, per chain.
 *
 * A subject decided at hop 1 skips the two tests behind it; one decided at
 * hop 2 skips one. The ceiling is every subject being decided at hop 1.
 *
 * The figure is shown beside the confidently-wrong count on purpose: a
 * confidently wrong decision saves tests too, so tests-saved alone rewards
 * exactly the behaviour you least want.
 */
export type TestsSavedRow = {
  hierarchy: string;
  label: string;
  saved: {
    mean: number;
    /** Lowest and highest observed across seeds. */
    min: number;
    max: number;
    n: number;
    /** Every subject decided at hop 1 — the most that could be saved. */
    ceiling: number;
  };
  confidentlyWrong: { mean: number; min: number; max: number; n: number };
};

const round = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));

export function TestsSaved({ rows }: { rows: TestsSavedRow[] }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      {rows.map((row) => {
        const share = row.saved.ceiling ? row.saved.mean / row.saved.ceiling : 0;
        return (
          <div
            key={row.hierarchy}
            className="rounded-lg border border-neutral-200 p-4 dark:border-neutral-800"
          >
            <h4 className="text-[11px] font-medium uppercase tracking-wide text-neutral-500 dark:text-neutral-400">
              {row.label}
            </h4>
            <p className="mt-2 flex items-baseline gap-2">
              <span className="text-3xl font-semibold tabular-nums tracking-tight">
                {round(row.saved.mean)}
              </span>
              <span className="text-sm text-neutral-500 dark:text-neutral-400">
                of {row.saved.ceiling} tests avoided
              </span>
            </p>
            <div
              className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-neutral-150 dark:bg-neutral-800"
              aria-hidden
            >
              <div
                className="h-full rounded-full bg-neutral-800 dark:bg-neutral-200"
                style={{ width: `${Math.min(100, share * 100)}%` }}
              />
            </div>
            <p className="mt-2 text-xs text-neutral-500 dark:text-neutral-400">
              {(share * 100).toFixed(1)}% of the maximum
              {row.saved.n > 1 && (
                <span className="text-neutral-400 dark:text-neutral-500">
                  {" "}
                  · {row.saved.min}–{row.saved.max} across {row.saved.n} seeds
                </span>
              )}
            </p>
            <p className="mt-3 border-t border-neutral-100 pt-2 text-xs text-neutral-500 dark:border-neutral-900 dark:text-neutral-400">
              <span className="tabular-nums font-medium text-neutral-700 dark:text-neutral-200">
                {round(row.confidentlyWrong.mean)}
              </span>{" "}
              subjects were decided confidently and wrongly — those tests were saved at the
              cost of a wrong answer.
            </p>
          </div>
        );
      })}
    </div>
  );
}
