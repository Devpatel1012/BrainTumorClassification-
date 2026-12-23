"use client";

import { motion } from "framer-motion";
import { RollingNumber } from "./RollingNumber";

import type { PredictionResponse } from "@/app/page";

const CLASSES = [
  { id: "glioma", label: "Glioma", color: "bg-red-400" },
  { id: "meningioma", label: "Meningioma", color: "bg-purple-400" },
  { id: "pituitary", label: "Pituitary tumor", color: "bg-orange-400" },
  { id: "notumor", label: "No tumor", color: "bg-teal-400" },
];

const CORNERS = [
  "top-4 left-4 border-t-2 border-l-2",
  "top-4 right-4 border-t-2 border-r-2",
  "bottom-4 left-4 border-b-2 border-l-2",
  "bottom-4 right-4 border-b-2 border-r-2",
];

export default function ResultsDashboard({ resultsData }: { resultsData: PredictionResponse | null }) {
  if (!resultsData) return null;

  const results = CLASSES.map((c) => ({ ...c, value: (resultsData.all_probabilities[c.id] ?? 0) * 100 })).sort(
    (a, b) => b.value - a.value,
  );

  return (
    <section id="results" className="min-h-screen w-full flex items-center justify-center px-4 pt-28 pb-16 relative z-30">
      <motion.div
        key={resultsData.image_url}
        initial={{ opacity: 0, y: 60 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring", stiffness: 100, damping: 20 }}
        className="glass-read rounded-3xl w-full max-w-5xl p-5 sm:p-8 md:p-12"
      >
        <div className="flex flex-col md:flex-row gap-8 md:gap-14 items-center">
          <div className="w-full max-w-sm md:max-w-none md:w-5/12 aspect-square rounded-2xl bg-black border border-white/20 relative overflow-hidden">
            {CORNERS.map((c) => (
              <div key={c} className={`absolute w-4 h-4 border-white/70 z-10 ${c}`} />
            ))}
            {/* eslint-disable-next-line @next/next/no-img-element -- served by the Flask backend */}
            <img src={resultsData.image_url} alt="The scan you uploaded" className="w-full h-full object-contain" />
          </div>

          <div className="w-full md:w-7/12">
            <span className="liquid-glass glass-tint rounded-full px-3.5 py-1 inline-block mb-4 text-xs font-medium text-[var(--color-accent)] font-body">
              Closest match
            </span>
            <h2 className="font-heading italic text-5xl md:text-6xl leading-none text-white mb-8">{results[0].label}</h2>

            <div className="space-y-5">
              {results.map((item, index) => (
                <div key={item.id}>
                  <div className="flex justify-between items-baseline mb-2 font-body text-white">
                    <span className={index === 0 ? "text-lg font-semibold" : "text-base text-white/85"}>{item.label}</span>
                    <span className={index === 0 ? "text-xl font-semibold" : "text-base text-white/85"}>
                      <RollingNumber value={item.value} />
                    </span>
                  </div>
                  <div className="h-1.5 w-full bg-white/15 rounded-full overflow-hidden">
                    <motion.div
                      className={`h-full w-full origin-left rounded-full ${item.color}`}
                      initial={{ scaleX: 0 }}
                      animate={{ scaleX: item.value / 100 }}
                      transition={{ type: "spring", stiffness: 80, damping: 25, delay: 0.3 + index * 0.1 }}
                    />
                  </div>
                </div>
              ))}
            </div>

            <p className="mt-8 font-body text-base text-white/85 leading-snug">
              A high score means the image resembles that class. It is not a diagnosis, so talk to a doctor about any
              real scan.
            </p>
          </div>
        </div>
      </motion.div>
    </section>
  );
}
