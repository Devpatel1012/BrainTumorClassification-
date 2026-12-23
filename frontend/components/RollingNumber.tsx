"use client";

import { useEffect } from "react";
import { motion, useSpring, useTransform } from "framer-motion";

/** Counts up to a percentage. Never shows a flat 100% or 0%, since model scores only approach them. */
export function RollingNumber({ value }: { value: number }) {
  const spring = useSpring(0, { damping: 30, stiffness: 100, mass: 1 });
  const display = useTransform(spring, (latest) => {
    if (latest > 99.9) return "> 99.9%";
    if (value > 0 && value < 0.1) return "< 0.1%";
    return `${Math.max(0, latest).toFixed(1)}%`;
  });

  useEffect(() => {
    spring.set(value);
  }, [spring, value]);

  return <motion.span className="tabular-nums">{display}</motion.span>;
}
