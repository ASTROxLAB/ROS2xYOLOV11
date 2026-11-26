// Small helpers shared by every part of the page.
/** The element with this id. Throws with the id when the page has none, so a typo shows up at once. */
export function $(id) {
    const el = document.getElementById(id);
    if (!el)
        throw new Error(`operator page: no element #${id}`);
    return el;
}
/** The element with this id, or null (for elements built at run time, e.g. camera pictures). */
export function byId(id) {
    return document.getElementById(id);
}
/** An icon from the sprite in index.html, e.g. icon("i-check"). */
export function icon(id) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "i");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(ns, "use");
    use.setAttribute("href", `#${id}`);
    svg.append(use);
    return svg;
}
/** Waits ms milliseconds. */
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
/** ?lang=en|km, ?tab=run|help|system, ?theme=light|dark in the address (e.g. a QR code on the tractor). */
export const URL_PARAMS = new URLSearchParams(location.search);
/** A choice remembered on this tablet, or null (also in private mode, where nothing is remembered). */
export function load(key) {
    try {
        return localStorage.getItem(key);
    }
    catch {
        return null;
    }
}
/** Remembers a choice on this tablet; does nothing in private mode. */
export function save(key, value) {
    try {
        localStorage.setItem(key, value);
    }
    catch {
        /* private mode: keep working without memory */
    }
}
