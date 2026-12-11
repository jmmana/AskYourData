import { useCallback, useEffect, useRef, useState } from "react";
import { useI18n } from "@/lib/i18n";
import { cn } from "@/lib/utils";
import {
  INFOGRAPHIC_CYCLE_SEC,
  INFOGRAPHIC_DURATION_SEC,
  renderMotionInfographic,
} from "./motionInfographicRenderer";

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function MotionInfographicPlayer({ className }: { className?: string }) {
  const { locale, t } = useI18n();
  const reduced = prefersReducedMotion();
  const [timeSec, setTimeSec] = useState<number>(() => (reduced ? INFOGRAPHIC_DURATION_SEC : 0));
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sizeRef = useRef({ width: 960, height: 540 });
  const timeRef = useRef(timeSec);

  const drawFrame = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const { width, height } = sizeRef.current;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(320, Math.round(width * dpr));
    const targetH = Math.max(180, Math.round(height * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    renderMotionInfographic(ctx, targetW, targetH, timeSec, {
      dynamicCamera: false,
      locale,
    });
  }, [locale, timeSec]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") {
      drawFrame();
      return;
    }
    const updateSize = () => {
      const rect = container.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        sizeRef.current = { width: rect.width, height: rect.height };
        drawFrame();
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(container);
    return () => ro.disconnect();
  }, [drawFrame]);

  useEffect(() => {
    drawFrame();
  }, [drawFrame]);

  useEffect(() => {
    if (reduced || typeof window === "undefined" || typeof window.requestAnimationFrame !== "function") {
      return;
    }
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      const next = (timeRef.current + dt) % INFOGRAPHIC_CYCLE_SEC;
      timeRef.current = next;
      setTimeSec(next);
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [reduced]);

  return (
    <div
      ref={containerRef}
      aria-label={t("auth.heroTitle")}
      className={cn("relative aspect-video w-full overflow-hidden", className)}
    >
      <canvas ref={canvasRef} className="block h-full w-full" />
    </div>
  );
}
