"use client";

import { motion } from "framer-motion";
import { ArrowUpRight } from "lucide-react";
import { FaLinkedin } from "react-icons/fa";
import MagneticWrapper from "./MagneticWrapper";
import BlurText from "./BlurText";

/* VGG16 output size after each block, read from the saved model. */
const LAYERS = [
  { size: 224, label: "Scan" },
  { size: 112, label: "Block 1" },
  { size: 56, label: "Block 2" },
  { size: 28, label: "Block 3" },
  { size: 14, label: "Block 4" },
  { size: 7, label: "Block 5" },
];

export default function InformationSection() {
  return (
    <section id="learn" className="w-full flex flex-col items-center pt-28 md:pt-36 relative z-30">
      <motion.div
        initial={{ opacity: 0, y: 40 }}
        whileInView={{ opacity: 1, y: 0 }}
        viewport={{ once: true, margin: "-100px" }}
        transition={{ type: "spring", stiffness: 100, damping: 20 }}
        className="w-full max-w-7xl px-4 sm:px-6 grid grid-cols-1 lg:grid-cols-2 gap-12 lg:gap-16 items-center"
      >
        <div className="flex flex-col items-start text-left">
          <span className="liquid-glass glass-tint rounded-full px-3.5 py-1 inline-block mb-6 text-xs font-medium text-[var(--color-accent)] font-body">
            Educational Archive
          </span>

          <h2>
            <BlurText
              text="Transfer Learning for Diagnostic Imaging."
              className="font-heading italic text-5xl md:text-6xl lg:text-7xl text-white leading-[0.95] tracking-tight mb-6"
              delay={120}
            />
          </h2>

          <p className="font-body text-subtext text-lg mb-10 leading-relaxed max-w-xl">
            The model starts from VGG16, a network that already learned edges, textures and shapes from everyday photos.
            Only its last block and a small classifier were retrained on brain MRIs, which takes far fewer scans than
            starting from nothing.
          </p>

          <div className="flex items-center gap-4 flex-wrap">
            <MagneticWrapper>
              <a
                href="https://dev.to/dev_patel_35864ca1db6093c/unlocking-accuracy-using-transfer-learning-with-fine-tuning-for-image-classification-2nho"
                target="_blank"
                rel="noopener noreferrer"
                className="bg-white text-black rounded-full px-6 py-3 font-body text-base font-semibold inline-flex items-center gap-2 whitespace-nowrap hover:bg-[#ECE9FF] transition-colors"
              >
                Read the article
                <ArrowUpRight className="w-4 h-4" />
              </a>
            </MagneticWrapper>
            <MagneticWrapper>
              <a
                href="https://github.com/Devpatel1012/BrainTumorClassification-"
                target="_blank"
                rel="noopener noreferrer"
                className="liquid-glass-strong glass-tint text-white rounded-full px-6 py-3 font-body text-base font-medium inline-flex items-center gap-2 whitespace-nowrap hover:bg-white/10 transition-colors"
              >
                View source
              </a>
            </MagneticWrapper>
          </div>
        </div>

        <figure className="glass-read rounded-3xl p-6 sm:p-10">
          <div className="@container flex items-end justify-between gap-1.5" aria-hidden="true">
            {LAYERS.map(({ size, label }, i) => {
              const last = i === LAYERS.length - 1;
              return (
                <div key={label} className="flex flex-col items-start gap-3" style={{ flexGrow: i === 0 ? 0 : 1 }}>
                  <motion.div
                    initial={{ opacity: 0, scale: 0.6 }}
                    whileInView={{ opacity: 1, scale: 1 }}
                    viewport={{ once: true }}
                    transition={{ delay: 0.2 + i * 0.12, duration: 0.5, ease: "easeOut" }}
                    className={`layer-map origin-bottom-left rounded-[3px] border ${
                      last ? "bg-[var(--color-accent)] border-[var(--color-accent)]" : "bg-white/15 border-white/60"
                    }`}
                    style={{ "--px": size } as React.CSSProperties}
                  />
                  <span className="font-body text-xs sm:text-sm leading-tight text-white whitespace-nowrap">
                    <span className={`hidden sm:block ${last ? "text-[var(--color-accent)] font-semibold" : ""}`}>{label}</span>
                    <span className="text-white/80 tabular-nums">{size}px</span>
                  </span>
                </div>
              );
            })}
          </div>
          <figcaption className="mt-8 pt-6 border-t border-white/20 font-body text-base text-white/85 leading-relaxed">
            <strong className="block font-heading italic font-normal text-3xl text-white mb-1">VGG16 architecture</strong>
            Each block halves the image, from 224 pixels wide down to 7. The green block is the one retrained on MRIs.
          </figcaption>
        </figure>
      </motion.div>

      <footer className="w-full max-w-7xl px-4 sm:px-6 mt-24 md:mt-32 py-6 border-t border-white/20">
        <div className="flex flex-wrap justify-between items-center gap-x-6 gap-y-2 text-white/80 text-sm font-body">
          <p>© 2026 BrainScan AI. For learning, not diagnosis.</p>
          <div className="flex flex-wrap items-center gap-x-6">
            <a href="mailto:devpatel1012@gmail.com" className="py-2 hover:text-white transition-colors">
              Contact
            </a>
            <a
              href="https://www.linkedin.com/in/manan-surati/"
              target="_blank"
              rel="noopener noreferrer"
              aria-label="Designed by Manan Surati, on LinkedIn"
              className="group inline-flex items-center gap-2 py-2 whitespace-nowrap hover:text-white transition-colors"
            >
              <span>
                Designed by <span className="font-medium text-white">Manan Surati</span>
              </span>
              <FaLinkedin aria-hidden="true" className="w-5 h-5 group-hover:text-[var(--color-accent)] transition-colors" />
            </a>
          </div>
        </div>
      </footer>
    </section>
  );
}
