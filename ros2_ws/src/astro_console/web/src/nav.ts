// Top bar switches: the page tabs (Run / Setup / How to use / System), the language (ខ្មែរ | EN) and Day / Night.
// Language and Day / Night are remembered on this tablet; until Day / Night is used the page follows the tablet.

import { setLang } from "./i18n.js";
import { $, load, save, URL_PARAMS } from "./util.js";

type Tab = "run" | "setup" | "help" | "system";
type Theme = "light" | "dark";

const TABS: readonly string[] = ["run", "setup", "help", "system"];
const isTab = (v: string | null | undefined): v is Tab => !!v && TABS.includes(v);
const asTheme = (v: string | null | undefined): Theme | null => (v === "light" || v === "dark" ? v : null);

function showTab(name: Tab): void {
  for (const tab of document.querySelectorAll<HTMLElement>(".tab[data-tab]"))
    tab.classList.toggle("on", tab.dataset.tab === name);
  for (const v of TABS) $(`view-${v}`).hidden = name !== v;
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
