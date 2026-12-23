"use client";

import { useEffect, useRef } from "react";
import { motion, useScroll, useTransform } from "framer-motion";

const TOTAL_FRAMES = 240;
const FRAME_WIDTH = 1920;
const FRAME_HEIGHT = 1080;
const DECODED_FRAMES = 9;

/** Every 32nd frame first, then the gaps, so scrolling works long before all 240 arrive. */
const LOAD_ORDER = [32, 16, 8, 4, 2, 1]
  .flatMap((step) => Array.from({ length: Math.ceil(TOTAL_FRAMES / step) }, (_, i) => i * step + 1))
  .filter((frame, i, all) => all.indexOf(frame) === i);

export default function CanvasComponent() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { scrollYProgress } = useScroll();
  const frameIndex = useTransform(scrollYProgress, [0, 1], [1, TOTAL_FRAMES]);

  // The brain leads the hero, then settles behind the content.
  const brainOpacity = useTransform(scrollYProgress, [0, 0.2, 0.34, 1], [1, 1, 0.6, 0.6]);
  const scrimOpacity = useTransform(scrollYProgress, [0, 0.2, 0.34, 1], [0.08, 0.08, 0.36, 0.36]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    const files = new Map<number, Blob>();
    const decoded = new Map<number, ImageBitmap>();
    const decoding = new Set<number>();
    let raf = 0;
    let cancelled = false;

    const byDistance = (frames: Iterable<number>) => {
      const target = Math.round(frameIndex.get());
      return [...frames].sort((a, b) => Math.abs(a - target) - Math.abs(b - target));
    };

    const draw = () => {
      raf = 0;
      const img = decoded.get(byDistance(decoded.keys())[0]);
      if (!img) return;
      // Same behavior as object-fit: cover.
      const scale = Math.max(canvas.width / img.width, canvas.height / img.height);
      const w = img.width * scale;
      const h = img.height * scale;
      ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
    };

    // Decode off the main thread, and only the frames near the current scroll position.
    // Holding all 240 decoded would take about 2 GB.
    const decodeNearby = () => {
      const wanted = byDistance(files.keys()).slice(0, DECODED_FRAMES);
      for (const [frame, bitmap] of decoded) {
        if (!wanted.includes(frame) && decoded.size > 1) {
          bitmap.close();
          decoded.delete(frame);
        }
      }
      for (const frame of wanted) {
        if (decoding.size >= 3) break;
        if (decoded.has(frame) || decoding.has(frame)) continue;
        decoding.add(frame);
        createImageBitmap(files.get(frame)!)
          .then((bitmap) => {
            if (cancelled) return bitmap.close();
            decoded.set(frame, bitmap);
          })
          .catch(() => files.delete(frame))
          .finally(() => {
            decoding.delete(frame);
            if (!cancelled) update();
          });
      }
    };

    const update = () => {
      decodeNearby();
      if (!raf) raf = requestAnimationFrame(draw);
    };

    const resize = () => {
      const { innerWidth: w, innerHeight: h, devicePixelRatio: dpr } = window;
      // Sharp on dense screens, but never more pixels than the frames contain.
      const ratio = Math.min(dpr || 1, 1 / Math.max(w / FRAME_WIDTH, h / FRAME_HEIGHT));
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
      update();
    };

    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const abort = new AbortController();
    for (const frame of still ? [1] : LOAD_ORDER) {
      fetch(`/frames/ezgif-frame-${String(frame).padStart(3, "0")}.jpg`, { signal: abort.signal })
        .then((res) => (res.ok ? res.blob() : Promise.reject(res.status)))
        .then((blob) => {
          files.set(frame, blob);
          update();
        })
        .catch(() => {
          // A missing frame is covered by its nearest neighbor.
        });
    }

    resize();
    window.addEventListener("resize", resize);
    const unsubscribe = frameIndex.on("change", update);
    return () => {
      cancelled = true;
      abort.abort();
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      unsubscribe();
      decoded.forEach((bitmap) => bitmap.close());
    };
  }, [frameIndex]);

  return (
    <div aria-hidden="true" className="fixed inset-0 -z-10 pointer-events-none">
      <motion.canvas ref={canvasRef} style={{ opacity: brainOpacity }} className="absolute inset-0 w-full h-full" />
      <motion.div style={{ opacity: scrimOpacity }} className="absolute inset-0 bg-[#150e42]" />
    </div>
  );
}
