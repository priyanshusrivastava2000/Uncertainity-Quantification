import type { Metadata } from "next";

import { ThemeToggle } from "@/components/ThemeToggle";

import "./globals.css";

export const metadata: Metadata = {
  title: "ADNI Explorer",
  description:
    "Compare 15 experiment variants from the Uncertainty Quantification pipeline.",
};

/**
 * Applies a pinned theme before first paint.
 *
 * Without this the server-rendered HTML carries no data-theme, so a viewer who
 * chose light on a dark-mode machine sees a dark flash until hydration. It runs
 * synchronously in <head>, reads one key, and does nothing when the viewer has
 * expressed no preference — the OS setting then applies on its own.
 */
const THEME_SCRIPT = `try{var t=localStorage.getItem("adni-explorer-theme");if(t==="light"||t==="dark"){document.documentElement.dataset.theme=t}}catch(e){}`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="bg-white text-neutral-900 antialiased dark:bg-neutral-950 dark:text-neutral-100">
        <div className="fixed right-4 top-4 z-50">
          <ThemeToggle />
        </div>
        {children}
      </body>
    </html>
  );
}
