import { useCallback, useEffect, useLayoutEffect, useState } from "react";

export type ColorSchemePreference = "system" | "light" | "dark";

function readSystemScheme(): "light" | "dark" {
  if (typeof window === "undefined" || !window.matchMedia) return "light";
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function readStoredPreference(): ColorSchemePreference {
  try {
    const val = localStorage.getItem("color-scheme");
    if (val === "light" || val === "dark") return val;
  } catch {
    // ignore storage errors
  }
  return "system";
}

function syncMetaTag(pref: ColorSchemePreference) {
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.setAttribute("content", pref === "system" ? "light dark" : pref);
  }
}

export function useColorScheme() {
  const [preference, setPreference] = useState<ColorSchemePreference>(() => readStoredPreference());
  const [systemScheme, setSystemScheme] = useState<"light" | "dark">(() => readSystemScheme());

  const renderedScheme: "light" | "dark" =
    preference === "system" ? systemScheme : preference;

  useLayoutEffect(() => {
    syncMetaTag(preference);
  }, [preference]);

  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return;
    const onChange = () => setSystemScheme(mq.matches ? "dark" : "light");
    mq.addEventListener("change", onChange);
    const onStorage = (ev: StorageEvent) => {
      if (ev.key === "color-scheme" || ev.key === null) setPreference(readStoredPreference());
    };
    window.addEventListener("storage", onStorage);
    return () => {
      mq.removeEventListener("change", onChange);
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  // Two-state comfort toggle following modern-web-guidance dark-mode-toggle:
  // Switch to opposite of what user sees; revert to system when target matches OS.
  const toggleScheme = useCallback(() => {
    const target: "light" | "dark" = renderedScheme === "dark" ? "light" : "dark";
    const next: ColorSchemePreference = target === systemScheme ? "system" : target;
    try {
      if (next === "system") {
        localStorage.removeItem("color-scheme");
      } else {
        localStorage.setItem("color-scheme", next);
      }
    } catch {
      // ignore storage errors
    }
    setPreference(next);
  }, [renderedScheme, systemScheme]);

  return { preference, renderedScheme, toggleScheme };
}
