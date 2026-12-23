"use client";

import { useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud } from "lucide-react";
import MagneticWrapper from "@/components/MagneticWrapper";
import BlurText from "@/components/BlurText";
import { BorderBeam } from "@/components/ui/BorderBeam";

import type { PredictionResponse } from "@/app/page";

const OFFLINE = "The model server isn’t answering. Check that Flask is running, then try again.";

async function classify(file: File): Promise<PredictionResponse> {
  const body = new FormData();
  body.append("file", file);
  let data: (PredictionResponse & { error?: string }) | undefined;
  try {
    data = await (await fetch("/api/predict", { method: "POST", body })).json();
  } catch {
    throw new Error(OFFLINE);
  }
  if (!data?.all_probabilities) throw new Error(data?.error ?? OFFLINE);
  return data;
}

export default function DiagnosticZone({ onScanComplete }: { onScanComplete: (data: PredictionResponse) => void }) {
  const [isDragging, setIsDragging] = useState(false);
  const [preview, setPreview] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (file: File | undefined) => {
    if (!file || preview) return;
    if (!file.type.startsWith("image/")) {
      setError(`${file.name} isn’t an image. Choose a JPG or PNG.`);
      return;
    }
    setError(null);
    const url = URL.createObjectURL(file);
    setPreview(url);
    try {
      onScanComplete(await classify(file));
    } catch (err) {
      setError(err instanceof Error ? err.message : OFFLINE);
    } finally {
      setPreview(null);
      URL.revokeObjectURL(url);
    }
  };

  return (
    <section id="diagnostics" className="min-h-screen w-full flex items-center justify-center pt-28 pb-16 relative z-20">
      <div className="w-full px-4 flex flex-col items-center justify-center">
        <div className="mb-10 md:mb-12 text-center flex flex-col items-center">
          <span className="liquid-glass glass-tint rounded-full px-3.5 py-1 inline-block mb-5 text-xs font-medium text-[var(--color-accent)] font-body">
            Diagnostic Interface
          </span>
          <h2>
            <BlurText
              text="Initialize Scan"
              className="text-5xl md:text-6xl lg:text-7xl font-heading italic text-white tracking-tight leading-[0.95] justify-center"
              delay={150}
            />
          </h2>
        </div>

        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            void handleFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        <div className="relative w-full max-w-3xl h-[320px] md:h-[400px]">
          <AnimatePresence mode="wait">
            {!preview ? (
              <motion.div
                key="upload"
                role="button"
                tabIndex={0}
                aria-label="Upload a brain MRI image"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.97 }}
                transition={{ duration: 0.35, ease: "easeOut" }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  void handleFile(e.dataTransfer.files[0]);
                }}
                onClick={() => inputRef.current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    inputRef.current?.click();
                  }
                }}
                className={`glass-read group relative w-full h-full rounded-3xl transition-colors duration-300 ${
                  isDragging ? "glass-read--active" : ""
                }`}
              >
                <BorderBeam duration={10} size={400} borderWidth={2} colorFrom="#A7F3D0" colorTo="#8C72CB" />

                <div
                  className={`absolute inset-3 sm:inset-4 rounded-2xl border-2 border-dashed transition-colors duration-300 flex flex-col items-center justify-center px-4 text-center pointer-events-none ${
                    isDragging ? "border-[var(--color-accent)]" : "border-white/35 group-hover:border-white/60"
                  }`}
                >
                  <MagneticWrapper>
                    <div className="flex flex-col items-center">
                      <div className="liquid-glass-strong rounded-full w-14 h-14 md:w-16 md:h-16 flex items-center justify-center mb-4 md:mb-5">
                        <UploadCloud
                          className={`w-6 h-6 md:w-8 md:h-8 transition-colors ${
                            isDragging ? "text-[var(--color-accent)]" : "text-white"
                          }`}
                        />
                      </div>
                      <h3 className="font-heading italic text-3xl md:text-4xl text-white mb-2">
                        {isDragging ? "Drop to scan MRI" : "Drag & drop an MRI image"}
                      </h3>
                      <p className="font-body text-subtext text-base max-w-sm leading-snug">
                        or click to upload a JPG or PNG. Crop out patient details first, because the server keeps a copy.
                      </p>
                    </div>
                  </MagneticWrapper>
                </div>
              </motion.div>
            ) : (
              <motion.div
                key="scanning"
                role="status"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.35 }}
                className="absolute inset-0 bg-[#070913]/90 rounded-3xl flex flex-col items-center justify-center gap-4 border border-white/20 overflow-hidden"
              >
                <BorderBeam duration={5} size={600} borderWidth={3} colorFrom="#ffffff" colorTo="#A7F3D0" />
                <div className="relative h-[72%] aspect-square rounded-2xl border border-white/15 overflow-hidden bg-black">
                  {/* eslint-disable-next-line @next/next/no-img-element -- local blob URL */}
                  <img src={preview} alt="The scan being analyzed" className="w-full h-full object-contain" />
                  <div className="scan-sweep absolute inset-0 border-b-2 border-[var(--color-accent)] bg-gradient-to-t from-[var(--color-accent)]/30 to-transparent to-30%" />
                </div>
                <p className="font-body text-base text-white">Analyzing your scan…</p>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <p role="alert" className="min-h-14 mt-4 max-w-xl text-center font-body text-base text-[#FFD9D2]">
          {error}
        </p>
      </div>
    </section>
  );
}
