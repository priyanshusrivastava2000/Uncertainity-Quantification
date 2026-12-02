import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /**
   * The detail route moved from /experiment/[id] to /experiments/[id] so the
   * list and the detail no longer differ by one character. Old links are kept
   * alive because some already exist in screenshots and notes.
   */
  async redirects() {
    return [
      { source: "/experiment/:id", destination: "/experiments/:id", permanent: false },
    ];
  },
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
