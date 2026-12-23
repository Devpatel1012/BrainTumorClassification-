"use client";

import { useEffect, useState } from "react";
import { useLenis } from "lenis/react";
import Preloader from "@/components/Preloader";
import Navbar from "@/components/Navbar";
import CanvasComponent from "@/components/CanvasComponent";
import HeroSection from "@/components/HeroSection";
import TechSection from "@/components/TechSection";
import DiagnosticZone from "@/components/DiagnosticZone";
import ResultsDashboard from "@/components/ResultsDashboard";
import InformationSection from "@/components/InformationSection";

export interface PredictionResponse {
  prediction: string;
  confidence: string;
  all_probabilities: Record<string, number>;
  image_url: string;
}

export default function Home() {
  const [scanComplete, setScanComplete] = useState<PredictionResponse | null>(null);
  const lenis = useLenis();

  // Move to the results once they are on the page and Lenis knows the new height.
  useEffect(() => {
    if (!scanComplete || !lenis) return;
    const timer = setTimeout(() => {
      lenis.resize();
      lenis.scrollTo("#results");
    }, 300);
    return () => clearTimeout(timer);
  }, [scanComplete, lenis]);

  return (
    <main className="relative min-h-screen w-full font-body selection:bg-cyan-400/30 selection:text-white">
      <Preloader />
      <Navbar hasResults={!!scanComplete} />
      <CanvasComponent />

      <div className="relative z-10 w-full">
        <HeroSection />

        {/* Gap to let the brain spin alone */}
        <div className="h-[35vh]" />

        <TechSection />
        <DiagnosticZone onScanComplete={setScanComplete} />
        <ResultsDashboard resultsData={scanComplete} />
        <InformationSection />
      </div>
    </main>
  );
}
