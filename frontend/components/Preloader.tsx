"use client";

import { motion } from "framer-motion";
import { useEffect, useState } from "react";

export default function Preloader() {
  const [complete, setComplete] = useState(false);

  useEffect(() => {
    const timer = setTimeout(() => {
      setComplete(true);
    }, 1500);
    
    return () => clearTimeout(timer);
  }, []);

  return (
    <motion.div
      initial={{ y: 0 }}
      animate={{ y: complete ? "-100vh" : 0 }}
      transition={{ duration: 0.72, ease: [0.76, 0, 0.24, 1] }}
      className="motion-reduce:hidden fixed inset-0 z-[100] flex flex-col items-center justify-center bg-[#070913] pointer-events-none"
    >
      <div className="relative w-64 h-64 flex items-center justify-center">
        {/* Brain Circuit Drawing */}
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="0.5"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="absolute inset-0 w-full h-full text-white drop-shadow-[0_0_15px_rgba(255,255,255,0.6)]"
        >
          {/* Main Brain Outline */}
          <motion.path
            d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 1.2, ease: "easeInOut" }}
          />
          {/* Inner Brain Wrinkles */}
          <motion.path
            d="M9 13a4.5 4.5 0 0 0 3-4"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.9, ease: "easeInOut", delay: 0.12 }}
          />
          <motion.path
            d="M6.003 5.125A3 3 0 0 0 6.401 6.5"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.6, ease: "easeInOut", delay: 0.24 }}
          />
          <motion.path
            d="M3.477 10.896a4 4 0 0 1 .585-.396"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.6, ease: "easeInOut", delay: 0.3 }}
          />
          <motion.path
            d="M6 18a4 4 0 0 1-1.967-.516"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.6, ease: "easeInOut", delay: 0.36 }}
          />
          
          {/* Circuits connecting outward */}
          <motion.path
            d="M12 13h4"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.72, ease: "easeInOut", delay: 0.48 }}
          />
          <motion.path
            d="M12 18h6a2 2 0 0 1 2 2v1"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.9, ease: "easeInOut", delay: 0.54 }}
          />
          <motion.path
            d="M12 8h8"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.72, ease: "easeInOut", delay: 0.6 }}
          />
          <motion.path
            d="M16 8V5a2 2 0 0 1 2-2"
            initial={{ pathLength: 0, opacity: 0 }}
            animate={{ pathLength: 1, opacity: 1 }}
            transition={{ duration: 0.72, ease: "easeInOut", delay: 0.66 }}
          />
          
          {/* Circuit Nodes */}
          {[
            { cx: 16, cy: 13 },
            { cx: 18, cy: 3 },
            { cx: 20, cy: 21 },
            { cx: 20, cy: 8 },
          ].map((node, i) => (
            <motion.circle
              key={i}
              cx={node.cx}
              cy={node.cy}
              r="0.5"
              fill="currentColor"
              initial={{ scale: 0, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ duration: 0.3, ease: "backOut", delay: 0.9 + i * 0.1 }}
            />
          ))}
        </svg>

      </div>
    </motion.div>
  );
}
