"use client";

import { motion, AnimatePresence } from "framer-motion";
import { Cpu, Zap, Target, ArrowRight, X } from "lucide-react";
import BlurText from "@/components/BlurText";
import { useEffect, useState } from "react";
import { useLenis } from "lenis/react";

const techItems = [
  {
    id: "transfer-learning",
    title: "Transfer Learning",
    subtitle: "Smart Adaptation",
    brief: "Our AI model doesn't start from scratch. It leverages a powerful neural network that has already learned to recognize millions of patterns from a vast collection of general images.",
    icon: Cpu,
    // Refined radial glow to blend perfectly with theme background
    glowColor: "rgba(140, 114, 203, 0.15)", 
    iconBg: "bg-[#8C72CB]/10",
    details: (
      <div className="space-y-6 text-white/85 text-base font-body leading-relaxed">
        <p>
          Our AI model doesn&apos;t start from scratch. It leverages a powerful neural network that has already learned to recognize millions of patterns from a vast collection of general images. This pre-trained knowledge is then adapted and fine-tuned for the specific task of classifying brain MRI scans.
        </p>
        <h4 className="text-2xl font-heading italic text-white">How it Works</h4>
        <ul className="space-y-4">
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#8C72CB] mt-2" />
            <span><strong className="text-white/90 font-medium">Foundation Building —</strong> The model first learns general visual features (like edges, textures, shapes) from a massive dataset (e.g., ImageNet).</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#8C72CB] mt-2" />
            <span><strong className="text-white/90 font-medium">Knowledge Transfer —</strong> We take this &quot;expert&quot; network and attach new, smaller layers specifically for our task.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#8C72CB] mt-2" />
            <span><strong className="text-white/90 font-medium">Fine-Tuning —</strong> The last VGG16 block and our new layers are then trained on brain MRIs. The earlier blocks stay as they were.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#8C72CB] mt-2" />
            <span><strong className="text-white/90 font-medium">Efficiency Boost —</strong> Reusing what the network already knows means it needs fewer medical images and less training time.</span>
          </li>
        </ul>
      </div>
    )
  },
  {
    id: "image-processing",
    title: "Image Processing",
    subtitle: "Preparing for Precision",
    brief: "For the AI to accurately analyze an MRI scan, the image needs careful preparation. This involves standardizing its size and normalizing pixel values.",
    icon: Zap,
    glowColor: "rgba(92, 159, 224, 0.15)",
    iconBg: "bg-[#5C9FE0]/10",
    details: (
      <div className="space-y-6 text-white/85 text-base font-body leading-relaxed">
        <p>
          For the AI to accurately analyze an MRI scan, the image needs careful preparation. This involves standardizing its size and normalizing pixel values to a specific range, ensuring the model receives consistent and optimal input.
        </p>
        <h4 className="text-2xl font-heading italic text-white">How it Works</h4>
        <ul className="space-y-4">
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#5C9FE0] mt-2" />
            <span><strong className="text-white/90 font-medium">Resizing —</strong> All uploaded images are automatically resized to a uniform dimension (224×224 pixels) to match the model&apos;s input requirements.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#5C9FE0] mt-2" />
            <span><strong className="text-white/90 font-medium">Normalization —</strong> Pixel values are transformed to a consistent scale via VGG16-specific mean subtraction and scaling.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#5C9FE0] mt-2" />
            <span><strong className="text-white/90 font-medium">Data Augmentation —</strong> During training, we artificially create variations of existing images, expanding the dataset and making the model more robust.</span>
          </li>
        </ul>
      </div>
    )
  },
  {
    id: "multi-class",
    title: "Multi-Class Detection",
    subtitle: "Detailed Insights",
    brief: "Our system performs multi-class classification, distinguishing between four specific brain conditions and providing probability scores for each.",
    icon: Target,
    glowColor: "rgba(167, 243, 208, 0.15)",
    iconBg: "bg-[#A7F3D0]/10",
    details: (
      <div className="space-y-6 text-white/85 text-base font-body leading-relaxed">
        <p>
          Our system performs multi-class classification, distinguishing between four specific brain conditions and providing a probability score for each category, indicating the AI&apos;s confidence.
        </p>
        <h4 className="text-2xl font-heading italic text-white">How it Works</h4>
        <ul className="space-y-4">
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#A7F3D0] mt-2" />
            <span><strong className="text-white/90 font-medium">Categorization —</strong> The model classifies MRI scans into four distinct categories: Glioma, Meningioma, Pituitary tumor, and No tumor.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#A7F3D0] mt-2" />
            <span><strong className="text-white/90 font-medium">Probability Output —</strong> For each scan, the AI generates probabilities for each category that sum to 100%.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#A7F3D0] mt-2" />
            <span><strong className="text-white/90 font-medium">Closest Match —</strong> The category with the highest score is shown first. It is a prediction, not a diagnosis.</span>
          </li>
          <li className="flex gap-3">
            <span className="shrink-0 w-1.5 h-1.5 rounded-full bg-[#A7F3D0] mt-2" />
            <span><strong className="text-white/90 font-medium">Comprehensive View —</strong> All category probabilities are displayed, offering a complete picture of the AI&apos;s assessment.</span>
          </li>
        </ul>
      </div>
    )
  }
];

const cardVariants = {
  hidden: { opacity: 0, y: 40 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: {
      delay: i * 0.15,
      duration: 0.6,
      ease: [0.25, 0.46, 0.45, 0.94] as const,
    },
  }),
};

export default function TechSection() {
  const [activeModal, setActiveModal] = useState<typeof techItems[0] | null>(null);
  const lenis = useLenis();

  useEffect(() => {
    if (activeModal) {
      document.body.style.overflow = 'hidden';
      lenis?.stop();
    } else {
      document.body.style.overflow = 'unset';
      lenis?.start();
    }
    return () => { 
      document.body.style.overflow = 'unset';
      lenis?.start();
    }
  }, [activeModal, lenis]);

  useEffect(() => {
    if (!activeModal) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setActiveModal(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeModal]);

  return (
    <>
      <section id="tech" className="min-h-screen w-full flex flex-col items-center justify-center pt-28 pb-16 relative z-20">

        {/* Section Header */}
        <div className="text-center mb-12 md:mb-14 relative z-10 w-full px-4">
          <div className="liquid-glass glass-tint rounded-full px-3.5 py-1 inline-block mb-6">
            <span className="text-xs font-medium text-[var(--color-accent)] font-body">
              Capabilities
            </span>
          </div>
          <BlurText
            text="Pro features. Zero complexity."
            className="text-5xl md:text-6xl lg:text-7xl font-heading italic text-white tracking-tight leading-[0.9] justify-center mx-auto"
            delay={150}
          />
          <motion.p
            initial={{ opacity: 0, y: 15 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ delay: 0.4, duration: 0.6 }}
            className="text-base md:text-lg text-subtext font-body leading-relaxed max-w-lg mt-5 mx-auto"
          >
            Three pillars of intelligence powering every scan — from data ingestion to diagnostic output.
          </motion.p>
        </div>

        {/* Cards */}
        <div className="w-full max-w-5xl mx-auto px-4 md:px-6 grid grid-cols-1 md:grid-cols-3 gap-5 md:gap-6 relative z-10">
          {techItems.map((item, i) => {
            const Icon = item.icon;
            return (
              <motion.div
                key={item.id}
                custom={i}
                variants={cardVariants}
                initial="hidden"
                whileInView="visible"
                viewport={{ once: true, margin: "-50px" }}
                className="group relative"
              >
                {/* Card */}
                <div className="glass-read rounded-3xl p-6 md:p-8 h-full flex flex-col relative overflow-hidden transition-colors duration-300 hover:border-white/50">

                  {/* Refined radial glow at top-left origin */}
                  <div 
                    className="absolute inset-0 pointer-events-none mix-blend-plus-lighter opacity-40" 
                    style={{ 
                      background: `radial-gradient(circle at 10% 10%, ${item.glowColor} 0%, transparent 70%)` 
                    }} 
                  />

                  {/* Icon */}
                  <div className={`relative z-10 w-12 h-12 rounded-2xl ${item.iconBg} border border-white/10 flex items-center justify-center mb-6`}>
                    <Icon className="w-5 h-5 text-white/80" />
                  </div>

                  {/* Title */}
                  <h3 className="relative z-10 font-heading italic text-3xl md:text-4xl text-white mb-1 leading-tight">
                    {item.title}
                  </h3>
                  <span className="relative z-10 text-sm font-body text-white/75 mb-4">
                    {item.subtitle}
                  </span>

                  {/* Description */}
                  <p className="relative z-10 font-body text-white/85 text-base leading-relaxed flex-1 mb-6">
                    {item.brief}
                  </p>

                  {/* Learn More */}
                  <button
                    onClick={() => setActiveModal(item)}
                    className="relative z-10 inline-flex items-center gap-2 text-[var(--color-accent)] hover:text-white font-body text-base font-medium py-1 transition-colors duration-300 group/btn self-start"
                  >
                    Learn More
                    <ArrowRight className="w-3.5 h-3.5 transition-transform duration-300 group-hover/btn:translate-x-1" />
                  </button>
                </div>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* Detail Modal */}
      <AnimatePresence>
        {activeModal && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="fixed inset-0 z-[100] flex items-center justify-center p-4 md:p-6"
            onClick={() => setActiveModal(null)}
          >
            {/* Backdrop */}
            <div className="absolute inset-0 bg-black/50 backdrop-blur-xl" />

            {/* Modal Content */}
            <motion.div
              className="relative w-full max-w-2xl glass-read glass-read--active rounded-[2rem] overflow-hidden shadow-[0_32px_64px_rgba(0,0,0,0.4)] max-h-[85vh] flex flex-col"
              role="dialog"
              aria-modal="true"
              aria-label={activeModal.title}
              onClick={(e) => e.stopPropagation()}
              initial={{ scale: 0.92, opacity: 0, y: 30 }}
              animate={{ scale: 1, opacity: 1, y: 0 }}
              exit={{ scale: 0.92, opacity: 0, y: 30 }}
              transition={{ type: "spring", stiffness: 350, damping: 30 }}
            >
              {/* Close */}
              <button
                type="button"
                autoFocus
                aria-label="Close"
                onClick={() => setActiveModal(null)}
                className="absolute top-5 right-5 z-20 text-white/80 hover:text-white transition-colors p-3 rounded-full liquid-glass"
              >
                <X className="w-4 h-4" />
              </button>

              {/* Scrollable body */}
              <div className="overflow-y-auto p-8 md:p-10" data-lenis-prevent>
                {/* Header */}
                <div className="flex items-start gap-4 mb-8">
                  <div className={`shrink-0 w-12 h-12 rounded-2xl ${activeModal.iconBg} border border-white/10 flex items-center justify-center`}>
                    <activeModal.icon className="w-5 h-5 text-white/80" />
                  </div>
                  <div>
                    <h3 className="text-4xl font-heading italic text-white leading-tight">
                      {activeModal.title}
                    </h3>
                    <span className="text-base font-body text-white/75">
                      {activeModal.subtitle}
                    </span>
                  </div>
                </div>

                {/* Divider */}
                <div className="h-px bg-white/10 mb-8" />

                {activeModal.details}
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
