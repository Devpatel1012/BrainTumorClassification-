"use client";

import { motion, AnimatePresence } from "framer-motion";
import { Menu, X } from "lucide-react";
import { FaGithub, FaLinkedin } from "react-icons/fa";
import { useState } from "react";
import MagneticWrapper from "./MagneticWrapper";
import { useLenis } from "lenis/react";

const navLinks = [
  { label: "Home", href: "#" },
  { label: "Technology", href: "#tech" },
  { label: "Diagnostics", href: "#diagnostics" },
  { label: "Results", href: "#results" },
];

export default function Navbar({ hasResults = false }: { hasResults?: boolean }) {
  const [isMobileMenuOpen, setIsMobileMenuOpen] = useState(false);
  const lenis = useLenis();

  const handleNavClick = (e: React.MouseEvent<HTMLAnchorElement>, href: string) => {
    e.preventDefault();
    setIsMobileMenuOpen(false);

    if (href === "#results" && !hasResults) {
      if (lenis) {
        lenis.scrollTo("#diagnostics", { duration: 1.4, easing: (t) => 1 - Math.pow(1 - t, 4) });
      } else {
        document.querySelector("#diagnostics")?.scrollIntoView({ behavior: "smooth" });
      }
      return;
    }

    if (lenis) {
      // scroll to top if #, otherwise scroll to target. Using a very soft custom easing and long duration.
      if (href === "#") {
        lenis.scrollTo(0, { duration: 1.4, easing: (t) => 1 - Math.pow(1 - t, 4) });
      } else {
        lenis.scrollTo(href, { duration: 1.4, easing: (t) => 1 - Math.pow(1 - t, 4) });
      }
    } else {
      if (href === "#") window.scrollTo({ top: 0, behavior: "smooth" });
      else document.querySelector(href)?.scrollIntoView({ behavior: "smooth" });
    }
  };

  return (
    <motion.nav
      initial={{ y: -100, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ delay: 1.6, duration: 1, type: "spring", stiffness: 100, damping: 20 }}
      className="fixed top-6 inset-x-4 md:inset-x-0 z-[80] mx-auto w-auto md:w-fit pointer-events-none"
    >
      <div className="nav-glass pointer-events-auto rounded-[32px] p-2">
        <motion.div 
          className={`flex flex-col w-full rounded-[32px] px-4 md:px-6 py-1.5`}
          animate={{ height: isMobileMenuOpen ? "auto" : "auto" }}
          transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
        >
          <div className="flex items-center justify-between gap-6 lg:gap-8 w-full md:w-auto">
            {/* Logo */}
            <a href="#" className="font-heading italic text-white text-xl md:text-2xl tracking-tight shrink-0 md:pr-4">
              BrainScan<span className="text-[var(--color-accent)] opacity-90">.AI</span>
            </a>

            {/* Hamburger Button (Mobile Only) */}
            <button
              type="button"
              aria-label={isMobileMenuOpen ? "Close menu" : "Open menu"}
              aria-expanded={isMobileMenuOpen}
              className="md:hidden text-white/80 p-2 hover:bg-white/10 rounded-full transition-colors"
              onClick={() => setIsMobileMenuOpen(!isMobileMenuOpen)}
            >
              {isMobileMenuOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
            </button>

            {/* Center Nav — Desktop */}
            <div className="hidden md:flex items-center gap-1">
              {navLinks.map((link) => (
                <a
                  key={link.label}
                  href={link.href}
                  onClick={(e) => handleNavClick(e, link.href)}
                  className="px-4 py-2 text-sm font-medium text-white/90 font-body hover:text-white hover:bg-white/10 rounded-full transition-all duration-300 relative overflow-hidden group"
                >
                  <span className="relative z-10">{link.label}</span>
                  <div className="absolute inset-0 bg-gradient-to-r from-white/0 via-white/10 to-white/0 translate-x-[-100%] group-hover:translate-x-[100%] transition-transform duration-700 ease-out z-0" />
                </a>
              ))}
            </div>

            {/* Right side Actions & Socials - Desktop */}
            <div className="hidden md:flex items-center gap-4 pl-4 border-l border-white/10">
              <div className="flex gap-3">
                <MagneticWrapper>
                  <a href="https://linkedin.com/in/devpatel" target="_blank" rel="noopener noreferrer" aria-label="LinkedIn" className="w-9 h-9 rounded-full bg-white/5 hover:bg-white/20 flex items-center justify-center text-white/80 hover:text-white transition-all duration-300 border border-white/5">
                    <FaLinkedin className="w-4 h-4" />
                  </a>
                </MagneticWrapper>
                <MagneticWrapper>
                  <a href="https://github.com/Devpatel1012" target="_blank" rel="noopener noreferrer" aria-label="GitHub" className="w-9 h-9 rounded-full bg-white/5 hover:bg-white/20 flex items-center justify-center text-white/80 hover:text-white transition-all duration-300 border border-white/5">
                    <FaGithub className="w-4 h-4" />
                  </a>
                </MagneticWrapper>
              </div>
            </div>
          </div>

          {/* Mobile Navigation Dropdown */}
          <AnimatePresence>
            {isMobileMenuOpen && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
                className="md:hidden flex flex-col gap-4 mt-4 pt-4 border-t border-white/10 overflow-hidden w-full pb-2"
              >
                <div className="flex flex-col gap-1 w-full">
                  {navLinks.map((link) => (
                    <a
                      key={link.label}
                      href={link.href}
                      onClick={(e) => handleNavClick(e, link.href)}
                      className="px-4 py-3 text-base font-medium text-white/80 font-body hover:bg-white/10 rounded-xl transition-all w-full"
                    >
                      {link.label}
                    </a>
                  ))}
                </div>
                
                <div className="flex items-center justify-between w-full px-4 pt-2">
                  <div className="flex gap-4">
                    <a href="https://linkedin.com/in/devpatel" target="_blank" rel="noopener noreferrer" aria-label="LinkedIn" className="text-white/80 hover:text-white transition-colors flex items-center justify-center h-10 w-10 bg-white/5 rounded-full">
                      <FaLinkedin className="w-5 h-5" />
                    </a>
                    <a href="https://github.com/Devpatel1012" target="_blank" rel="noopener noreferrer" aria-label="GitHub" className="text-white/80 hover:text-white transition-colors flex items-center justify-center h-10 w-10 bg-white/5 rounded-full">
                      <FaGithub className="w-5 h-5" />
                    </a>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </motion.nav>
  );
}
