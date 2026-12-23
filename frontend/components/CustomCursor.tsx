"use client";

import { useEffect, useState } from "react";
import { motion, useMotionValue, useSpring } from "framer-motion";

const SPRING = { damping: 40, stiffness: 900, mass: 0.4 };

export default function CustomCursor() {
  const [overAction, setOverAction] = useState(false);
  const x = useMotionValue(-100);
  const y = useMotionValue(-100);
  const springX = useSpring(x, SPRING);
  const springY = useSpring(y, SPRING);

  useEffect(() => {
    const move = (e: MouseEvent) => {
      x.set(e.clientX - 6);
      y.set(e.clientY - 6);
      setOverAction(e.target instanceof Element && !!e.target.closest("a, button, [role='button']"));
    };
    window.addEventListener("mousemove", move);
    return () => window.removeEventListener("mousemove", move);
  }, [x, y]);

  return (
    <motion.div
      aria-hidden="true"
      className="custom-cursor fixed top-0 left-0 w-3 h-3 bg-white rounded-full pointer-events-none z-[9999]"
      style={{ x: springX, y: springY, mixBlendMode: "difference" }}
      animate={{ scale: overAction ? 2.6 : 1 }}
      transition={{ duration: 0.2, ease: "easeOut" }}
    />
  );
}
