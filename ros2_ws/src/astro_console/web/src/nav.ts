// Top bar: page tabs, Rotate, language and day / night.
// Language and Day / Night are remembered on this tablet; until Day / Night is used the page follows the tablet.

import { setLang } from "./i18n.js";
import { resetRotatedScroll } from "./swipe.js";
import { $, byId, IN_APP_VIEW, load, save, URL_PARAMS } from "./util.js";

type Tab = "run" | "setup" | "help" | "system";
type Theme = "light" | "dark";

const TABS: readonly string[] = ["run", "setup", "help", "system"];
const isTab = (v: string | null | undefined): v is Tab => !!v && TABS.includes(v);
const asTheme = (v: string | null | undefined): Theme | null => (v === "light" || v === "dark" ? v : null);

// Rotate: for a phone held sideways whose browser stays upright (Wi-Fi sign-in window, rotation lock).
// Android Chrome: real landscape (full screen + orientation lock), so the keyboard and lists turn too.
// Elsewhere the page draws itself turned (html[data-rotate="landscape"], css/base.css), remembered on this phone.
let wantTurned = load("sprayerRotate") === "1";
let locked = false; // real landscape, held by the browser

// The screen is upright. Asks the screen, not the window: the keyboard makes the window low, not landscape.
function screenUpright(): boolean {
  const type = screen.orientation?.type;
  return type ? type.startsWith("portrait") : window.innerWidth < window.innerHeight;
}

// a text box or list has the focus (the keyboard may be open)
function typing(): boolean {
  const el = document.activeElement;
  return el instanceof HTMLInputElement || el instanceof HTMLSelectElement || el instanceof HTMLTextAreaElement;
}

function syncViewport(): void {
  const root = document.documentElement;
  // Page drawn turned: it is as wide as the screen is tall, and a keyboard opening in a sign-in window makes
  // the window lower. Keep the size while typing, or the page would jump to a narrow layout under the finger.
  if (!(root.dataset.rotate === "landscape" && typing())) {
    root.style.setProperty("--win-w", `${window.innerWidth}px`);
    root.style.setProperty("--win-h", `${window.innerHeight}px`);
  }
  if (wantTurned && !locked && !typing() && !screenUpright() && window.innerWidth > window.innerHeight) {
    wantTurned = false; // the browser turns by itself: drawing the page turned is not needed
    save("sprayerRotate", "0");
  }
  const mode = locked ? "locked" : wantTurned ? "landscape" : "";
  if (mode) root.dataset.rotate = mode;
  else delete root.dataset.rotate;
  if (mode !== "landscape") resetRotatedScroll();
  byId("rotate-btn")?.setAttribute("aria-pressed", String(mode !== ""));
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return Promise.race([p, new Promise<never>((_, reject) => setTimeout(() => reject(new Error("timeout")), ms))]);
}

async function leaveFullscreen(): Promise<void> {
  if (document.fullscreenElement) await document.exitFullscreen().catch(() => undefined);
}

// full screen, then hold landscape; false where the browser cannot (iPhone, sign-in window)
async function lockLandscape(): Promise<boolean> {
  if (IN_APP_VIEW || !document.fullscreenEnabled || typeof screen.orientation?.lock !== "function") return false;
  try {
    await withTimeout(document.documentElement.requestFullscreen({ navigationUI: "hide" }), 1500);
    await withTimeout(screen.orientation.lock("landscape"), 1500);
    return true;
  } catch {
    await leaveFullscreen();
    return false;
  }
}

async function toggleRotate(): Promise<void> {
  if (document.documentElement.dataset.rotate) {
    wantTurned = false;
    if (locked) {
      locked = false;
      screen.orientation?.unlock();
      await leaveFullscreen();
    }
  } else if (await lockLandscape()) {
    locked = true;
  } else {
    wantTurned = true;
  }
  save("sprayerRotate", wantTurned ? "1" : "0");
  syncViewport();
}

function showTab(name: Tab): void {
  for (const tab of document.querySelectorAll<HTMLElement>(".tab[data-tab]"))
    tab.classList.toggle("on", tab.dataset.tab === name);
  for (const v of TABS) $(`view-${v}`).hidden = name !== v;
  // the new page starts at its top (the browser scrolls the page; turned by Rotate, swipe.ts does)
  window.scrollTo(0, 0);
  resetRotatedScroll();
}

function isDark(): boolean {
  const theme = asTheme(document.documentElement.dataset.theme);
  return theme ? theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
}

/** theme: chosen on this tablet, or null = follow the tablet's own setting. Highlights the current choice. */
function applyTheme(theme: Theme | null): void {
  if (theme) document.documentElement.dataset.theme = theme;
  const dark = isDark();
  for (const b of document.querySelectorAll<HTMLElement>("[data-theme-set]"))
    b.setAttribute("aria-checked", String((b.dataset.themeSet === "dark") === dark));
}

/** Wires the top bar. onLanguage() redraws every text after a language change. */
export function initNav(onLanguage: () => void): void {
  for (const tab of document.querySelectorAll<HTMLElement>(".tab[data-tab]"))
    tab.addEventListener("click", () => {
      if (isTab(tab.dataset.tab)) showTab(tab.dataset.tab);
    });
  const tabParam = URL_PARAMS.get("tab");
  if (isTab(tabParam)) showTab(tabParam);

  byId("rotate-btn")?.addEventListener("click", () => void toggleRotate());
  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement) locked = false; // Back left full screen: the browser let go of landscape too
    syncViewport();
  });
  screen.orientation?.addEventListener("change", syncViewport);
  window.addEventListener("resize", syncViewport);
  document.addEventListener("focusout", () => setTimeout(syncViewport, 300)); // the keyboard has closed by then
  syncViewport();

  for (const b of document.querySelectorAll<HTMLElement>("[data-lang-set]"))
    b.addEventListener("click", () => {
      setLang(b.dataset.langSet === "en" ? "en" : "km");
      onLanguage();
    });

  const themeParam = asTheme(URL_PARAMS.get("theme"));
  if (themeParam) save("sprayerTheme", themeParam);
  for (const b of document.querySelectorAll<HTMLElement>("[data-theme-set]"))
    b.addEventListener("click", () => {
      const theme = asTheme(b.dataset.themeSet) ?? "light";
      save("sprayerTheme", theme);
      applyTheme(theme);
    });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(null));
  applyTheme(asTheme(load("sprayerTheme")));
}
