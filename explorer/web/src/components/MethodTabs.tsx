/**
 * The three method tabs.
 *
 * Links, not client state: the active tab lives in the URL, so a tab is
 * linkable and the page stays a Server Component.
 */
import Link from "next/link";

import { METHOD_COPY, METHODS, type MethodName } from "@/lib/methods";

export function MethodTabs({ active }: { active: MethodName }) {
  return (
    <nav
      className="flex gap-1 border-b border-neutral-200 dark:border-neutral-800"
      aria-label="Experiment"
    >
      {METHODS.map((method) => {
        const isActive = method === active;
        return (
          <Link
            key={method}
            href={method === "baseline" ? "/" : `/?method=${method}`}
            aria-current={isActive ? "page" : undefined}
            className={`-mb-px border-b-2 px-4 py-2 text-sm transition-colors ${
              isActive
                ? "border-neutral-900 font-medium text-neutral-900 dark:border-neutral-100 dark:text-neutral-50"
                : "border-transparent text-neutral-500 hover:text-neutral-800 dark:text-neutral-400 dark:hover:text-neutral-200"
            }`}
          >
            {METHOD_COPY[method].title}
          </Link>
        );
      })}
    </nav>
  );
}
