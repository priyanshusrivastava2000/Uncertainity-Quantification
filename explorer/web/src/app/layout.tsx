import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ADNI Explorer",
  description:
    "Compare 15 experiment variants from the Uncertainty Quantification pipeline.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body className="bg-white text-neutral-900 antialiased dark:bg-neutral-950 dark:text-neutral-100">
        {children}
      </body>
    </html>
  );
}
