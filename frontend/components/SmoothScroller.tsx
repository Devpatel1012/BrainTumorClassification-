"use client";

import { MotionConfig } from "framer-motion";
import { ReactLenis } from "lenis/react";

export default function SmoothScroller({ children }: { children: React.ReactNode }) {
  return (
    <MotionConfig reducedMotion="user">
      <ReactLenis root options={{ lerp: 0.1, smoothWheel: true }}>
        {children}
      </ReactLenis>
    </MotionConfig>
  );
}
