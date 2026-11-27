import { useEffect, useRef, useState } from "react";

export function useAnimatedNumber(
  target: number, decimals = 0, duration: "base" | "slow" = "base",
): number {
  const [display, setDisplay] = useState(target);
  const currentRef = useRef(target);

  useEffect(() => {
    const motion = window.matchMedia("(prefers-reduced-motion: no-preference)");
    const durationMs = parseFloat(getComputedStyle(document.documentElement)
      .getPropertyValue(`--motion-${duration}`));
    const finish = () => {
      currentRef.current = target;
      setDisplay(target);
    };

    const startVal = currentRef.current;
    const delta = target - startVal;
    if (!motion.matches || !(durationMs > 0) || Math.abs(delta) < 1e-6) {
      finish();
      return;
    }

    let rafId = 0;
    const t0 = performance.now();
    const factor = 10 ** decimals;

    const tick = (now: number) => {
      const progress = Math.min(1, (now - t0) / durationMs);
      // Matches --ease-apple, whose control points make x approximately linear.
      const eased = 1 - (1 - progress) ** 3;
      const val = Math.round((startVal + delta * eased) * factor) / factor;
      currentRef.current = val;
      setDisplay(val);
      if (progress < 1) {
        rafId = requestAnimationFrame(tick);
      } else {
        finish();
      }
    };

    rafId = requestAnimationFrame(tick);
    const onPreferenceChange = () => {
      if (!motion.matches) {
        cancelAnimationFrame(rafId);
        finish();
      }
    };
    motion.addEventListener("change", onPreferenceChange);
    return () => {
      cancelAnimationFrame(rafId);
      motion.removeEventListener("change", onPreferenceChange);
    };
  }, [target, decimals, duration]);

  return display;
}
