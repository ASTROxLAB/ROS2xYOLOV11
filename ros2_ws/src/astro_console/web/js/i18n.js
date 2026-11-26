// Khmer by default, English with one tap. The sentences are in text.ts.
import { TEXT } from "./text.js";
import { load, save, URL_PARAMS } from "./util.js";
const fromUrl = URL_PARAMS.get("lang");
if (fromUrl === "en" || fromUrl === "km")
    save("sprayerLang", fromUrl);
let lang = load("sprayerLang") === "en" ? "en" : "km";
export const currentLang = () => lang;
// the caller redraws the page
export function setLang(next) {
    lang = next;
    save("sprayerLang", next);
}
// sentence for key, {name} filled from vars
export function t(key, vars) {
    let s = TEXT[lang][key] || TEXT.en[key];
    for (const [k, v] of Object.entries(vars ?? {}))
        s = s.replace(`{${k}}`, String(v));
    return s;
}
export const isTextKey = (key) => Object.hasOwn(TEXT.en, key);
// for keys built at run time, fallback when there is no sentence
export function tryT(key, fallback, vars) {
    return isTextKey(key) ? t(key, vars) : fallback;
}
// blocked reason from spray_logic.cpp -> [what is wrong, what to do]
export function reasonKeys(r) {
    if (r.startsWith("valve board not answering"))
        return [t("r_board"), t("a_board")];
    if (r.startsWith("emergency stop"))
        return [t("r_estop"), t("a_estop")];
    if (r.startsWith("valve board fault")) {
        const code = r.match(/fault (\d+)/)?.[1] ?? "?";
        return [t("r_fault", { code }), t("a_fault")];
    }
    if (r.startsWith("boom is not lowered"))
        return [t("r_boom"), t("a_boom")];
    if (r.startsWith("vision program"))
        return [t("r_vision"), t("a_vision")];
    if (r.startsWith("no speed"))
        return [t("r_speed"), t("a_speed")];
    return [r, ""];
}
// fill every [data-i18n] element
export function translatePage() {
    document.documentElement.lang = lang;
    for (const el of document.querySelectorAll("[data-i18n]")) {
        const key = el.dataset.i18n ?? "";
        el.textContent = tryT(key, key);
    }
    for (const b of document.querySelectorAll("[data-lang-set]"))
        b.setAttribute("aria-checked", String(b.dataset.langSet === lang));
}
