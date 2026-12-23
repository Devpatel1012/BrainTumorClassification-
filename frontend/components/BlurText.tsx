"use client";

import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";

interface BlurTextProps {
  text: string;
  className?: string;
  delay?: number;
  direction?: "bottom" | "top" | "left" | "right";
  splitBy?: "words" | "letters";
  animateOnMount?: boolean;
  /** Seconds to wait before the first word. */
  startDelay?: number;
}

export default function BlurText({
  text,
  className = "",
  delay = 200,
  direction = "bottom",
  splitBy = "words",
  animateOnMount = false,
  startDelay = 0,
}: BlurTextProps) {
  const ref = useRef<HTMLSpanElement>(null);
  const [isInView, setIsInView] = useState(animateOnMount);

  useEffect(() => {
    if (animateOnMount) return;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setIsInView(true);
          observer.disconnect();
        }
      },
      { threshold: 0.2 }
    );

    if (ref.current) {
      observer.observe(ref.current);
    }

    return () => observer.disconnect();
  }, [animateOnMount]);

  const elements = splitBy === "words" ? text.split(" ") : Array.from(text);

  const getVariants = (index: number) => {
    const isVertical = direction === "bottom" || direction === "top";
    const offset = direction === "bottom" || direction === "right" ? 50 : -50;

    const hidden = {
      filter: "blur(10px)",
      opacity: 0,
      ...(isVertical ? { y: offset } : { x: offset }),
    };

    const visible = {
      filter: "blur(0px)",
      opacity: 1,
      ...(isVertical ? { y: 0 } : { x: 0 }),
      transition: {
        duration: 0.7,
        delay: startDelay + index * (delay / 1000),
        ease: "easeOut" as const,
      },
    };

    return { hidden, visible };
  };

  return (
    <span ref={ref} className={`flex flex-wrap ${className}`}>
      {elements.map((element, index) => (
        <motion.span
          key={index}
          variants={getVariants(index)}
          initial="hidden"
          animate={isInView ? "visible" : "hidden"}
          className="inline-block"
          style={{ marginRight: splitBy === "words" && index < elements.length - 1 ? "0.24em" : undefined }}
        >
          {element}
        </motion.span>
      ))}
    </span>
  );
}
