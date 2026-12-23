"use client";

import { motion, useScroll, useTransform } from "framer-motion";
import { ArrowUpRight } from "lucide-react";
import MagneticWrapper from "@/components/MagneticWrapper";
import BlurText from "@/components/BlurText";
import { useLenis } from "lenis/react";
import { Spotlight } from "@/components/ui/Spotlight";

const rise = (delay: number) => ({
  initial: { opacity: 0, y: 20, filter: "blur(10px)" },
  animate: { opacity: 1, y: 0, filter: "blur(0px)" },
  transition: { delay, duration: 0.6, ease: "easeOut" as const },
});

export default function HeroSection() {
  const { scrollYProgress } = useScroll();
  const lenis = useLenis();

  const opacity = useTransform(scrollYProgress, [0, 0.12, 1], [1, 0, 0]);
  const y = useTransform(scrollYProgress, [0, 0.2, 1], [0, -150, -150]);

  return (
    <section className="h-[150vh] w-full relative overflow-hidden">
      <Spotlight className="-top-40 left-0 md:left-60 md:-top-20" fill="white" />

      {/* Text sits above and below the brain, never on it. Offsets live in globals.css. */}
      <motion.div style={{ opacity, y }} className="hero-fold relative z-10 w-full text-center">
        <div className="hero-above px-4 flex flex-col items-center">
          <motion.div
            {...rise(1.9)}
            className="[@media(max-height:740px)]:hidden liquid-glass glass-tint rounded-full px-1 py-1 inline-flex items-center gap-2 mb-4 md:mb-5"
          >
            <span className="bg-[var(--color-accent)] text-black rounded-full px-3 py-1 text-xs font-semibold font-body">
              New
            </span>
            <span className="text-[var(--color-accent)] text-xs font-body font-medium pr-3">
              AI-Powered Brain Tumor Detection
            </span>
          </motion.div>

          <h1>
            <BlurText
              text="Precision Intelligence."
              className="hero-title font-heading italic text-white justify-center"
              delay={100}
              startDelay={1.7}
              direction="bottom"
              animateOnMount
            />
          </h1>
        </div>

        <div className="hero-below px-6 flex flex-col items-center">
          <motion.p {...rise(2.2)} className="text-base md:text-lg text-subtext font-body leading-snug max-w-lg text-balance">
            Upload a brain MRI and see how a deep learning model classifies it, in seconds.
          </motion.p>

          <motion.div {...rise(2.4)} className="mt-4 md:mt-5">
            <MagneticWrapper>
              <button
                onClick={() => lenis?.scrollTo("#diagnostics")}
                className="bg-white text-black shadow-[0_0_40px_rgba(255,255,255,0.3)] rounded-full pl-7 pr-4 py-3 font-body text-base font-semibold inline-flex items-center gap-3 whitespace-nowrap hover:bg-[#ECE9FF] transition-colors group"
              >
                Initialize Diagnostic Scan
                <span className="w-7 h-7 rounded-full bg-black/10 flex items-center justify-center group-hover:bg-black/20 transition-colors">
                  <ArrowUpRight className="w-4 h-4" />
                </span>
              </button>
            </MagneticWrapper>
          </motion.div>
        </div>
      </motion.div>
    </section>
  );
}
