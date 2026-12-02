// small helpers
// element by id, throws so a typo shows up at once
export function $(id) {
    const el = document.getElementById(id);
    if (!el)
        throw new Error(`operator page: no element #${id}`);
    return el;
}
// element by id or null, for elements built at run time
export function byId(id) {
    return document.getElementById(id);
}
// icon from the sprite in index.html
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
export const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
// ?lang=en|km, ?tab=run|setup|help|system, ?theme=light|dark (for a QR code on the tractor)
export const URL_PARAMS = new URLSearchParams(location.search);
const UA = navigator.userAgent;
// Wi-Fi sign-in window or a browser inside another app (Android WebView, iPhone without Safari): no printing, no
// file downloads, no full screen there
export const IN_APP_VIEW = /\bwv\b/.test(UA) || (/iPhone|iPad|iPod/.test(UA) && !/Safari\//.test(UA));
// value saved on this tablet, null in private mode
export function load(key) {
    try {
        return localStorage.getItem(key);
    }
    catch {
        return null;
    }
}
// does nothing in private mode
export function save(key, value) {
    try {
        localStorage.setItem(key, value);
    }
    catch {
        /* private mode: keep working without memory */
    }
}
