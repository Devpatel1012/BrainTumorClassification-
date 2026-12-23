import type { NextConfig } from "next";

// Where the Flask API runs. Set BACKEND_URL when it is hosted elsewhere.
const BACKEND_URL = process.env.BACKEND_URL ?? "http://127.0.0.1:5000";

const nextConfig: NextConfig = {
  // Keep Next.js from picking a parent folder that also has a lockfile.
  turbopack: { root: __dirname },
  async rewrites() {
    return [
      {
        source: "/api/predict",
        destination: `${BACKEND_URL}/predict`,
      },
      {
        source: "/static/:path*",
        destination: `${BACKEND_URL}/static/:path*`,
      },
    ];
  },
};

export default nextConfig;
