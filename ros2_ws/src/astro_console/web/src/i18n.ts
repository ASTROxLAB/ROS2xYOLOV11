// Language: Khmer by default, English with one tap. The sentences themselves are in text.ts.

import { TEXT, type TextKey } from "./text.js";
import { load, save, URL_PARAMS } from "./util.js";

export type Lang = "km" | "en";

const fromUrl = URL_PARAMS.get("lang");
if (fromUrl === "en" || fromUrl === "km") save("sprayerLang", fromUrl);
let lang: Lang = load("sprayerLang") === "en" ? "en" : "km";

/** The language shown now. */
export const currentLang = (): Lang => lang;

/** Switches the language and remembers it on this tablet (the caller redraws the page). */
export function setLang(next: Lang): void {
  lang = next;
  save("sprayerLang", next);
}

/** The sentence for key in the current language, with {name} filled from vars (e.g. t("sprays", { n: 3 })). */
export function t(
  key: TextKey,
  vars?: Record<string, string | number>,
): string {
  let s = TEXT[lang][key] || TEXT.en[key];
  for (const [k, v] of Object.entries(vars ?? {}))
    s = s.replace(`{${k}}`, String(v));
  return s;
}

/** True when key names a sentence in text.ts. */
export const isTextKey = (key: string): key is TextKey =>
  Object.hasOwn(TEXT.en, key);

/** For names built at run time (data-i18n, "t_" + a reply key): the sentence, or fallback when there is none. */
export function tryT(
  key: string,
  fallback: string,
  vars?: Record<string, string | number>,
): string {
  return isTextKey(key) ? t(key, vars) : fallback;
}

/** A reason from the spray program (fixed English wording in spray_logic.cpp) -> [what is wrong, what to do]. */
export function reasonKeys(r: string): [string, string] {
  if (r.startsWith("valve board not answering"))
    return [t("r_board"), t("a_board")];
  if (r.startsWith("emergency stop")) return [t("r_estop"), t("a_estop")];
  if (r.startsWith("valve board fault")) {
    const code = r.match(/fault (\d+)/)?.[1] ?? "?";
    return [t("r_fault", { code }), t("a_fault")];
  }
  if (r.startsWith("boom is not lowered")) return [t("r_boom"), t("a_boom")];
  if (r.startsWith("vision program")) return [t("r_vision"), t("a_vision")];
  if (r.startsWith("no speed")) return [t("r_speed"), t("a_speed")];
  return [r, ""];
}

/** Fills every [data-i18n] element and highlights the current language in the top bar. */
export function translatePage(): void {
  document.documentElement.lang = lang;
  for (const el of document.querySelectorAll<HTMLElement>("[data-i18n]")) {
    const key = el.dataset.i18n ?? "";
    el.textContent = tryT(key, key);
  }
  for (const b of document.querySelectorAll<HTMLElement>("[data-lang-set]"))
    b.setAttribute("aria-checked", String(b.dataset.langSet === lang));
}
