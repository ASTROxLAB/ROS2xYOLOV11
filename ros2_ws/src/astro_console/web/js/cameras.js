// Cameras and nozzles: one column per camera (left camera on the left) with its live picture and, underneath, its
// nozzle lights lined up with the strip each nozzle sprays. Also the Nozzle test switch.
import { send } from "./api.js";
import { currentLang, t } from "./i18n.js";
import { app } from "./state.js";
import { $, byId, sleep } from "./util.js";
const SIDE_ORDER = { left: 0, center: 1, right: 2 };
const started = new Set();
let built = ""; // camera layout + language the columns were last built for
function camerasWanted() {
    return !document.hidden && (!$("view-run").hidden || !$("view-setup").hidden);
}
/**
 * Shows camera `cam` live: asks for the next picture only after the last one arrived (/frame.jpg long-polls up to
 * 1 s), so a slow Wi-Fi gives fewer pictures per second but never a growing delay.
 */
function startCamera(cam) {
    if (started.has(cam))
        return;
    started.add(cam);
    void (async () => {
        let after = 0;
        for (;;) {
            while (!camerasWanted())
                await sleep(300); // hidden tab or other page: free the connection for commands
            try {
                const r = await fetch(`/frame.jpg?cam=${cam}&after=${after}`, { cache: "no-store" });
                if (r.status === 200) {
                    after = Number(r.headers.get("X-Seq")) || after + 1;
                    await showPicture(cam, URL.createObjectURL(await r.blob()));
                }
                else if (r.status !== 204) {
                    await sleep(1000);
                }
            }
            catch {
                await sleep(1000); // tractor not reachable: try again
            }
        }
    })();
}
/** Loads the picture off-screen first, then swaps it in: no blank frame, no flicker. */
async function showPicture(cam, url) {
    const next = new Image();
    // load, not decode(): decode() can wait forever in some browsers; the 3 s guard keeps the loop going.
    const loaded = await new Promise((resolve) => {
        const guard = setTimeout(() => resolve(false), 3000);
        next.onload = () => {
            clearTimeout(guard);
            resolve(true);
        };
        next.onerror = () => {
            clearTimeout(guard);
            resolve(false);
        };
        next.src = url;
    });
    const img = byId(`cam-${cam}`);
    if (!loaded || !img) {
        URL.revokeObjectURL(url);
        return;
    }
    const before = img.dataset.url;
    const ar = (next.naturalWidth / next.naturalHeight).toFixed(4);
    img.src = url;
    img.dataset.url = url;
    img.dataset.shown = "1";
    img.closest(".camcol")?.style.setProperty("--ar", ar);
    // Mirror the same frame onto the Setup tab's zone preview without opening a second stream.
    const simg = byId(`setup-cam-${cam}`);
    if (simg) {
        simg.src = url;
        simg.dataset.shown = "1";
        simg.closest(".zone-cam")?.style.setProperty("--ar", ar);
    }
    if (before)
        setTimeout(() => URL.revokeObjectURL(before), 1000);
}
/** Copies the latest live frame (if any) into a newly built Setup camera preview image. */
export function syncPreviewFrame(cam, target) {
    const src = byId(`cam-${cam}`);
    if (src?.dataset.url && src.dataset.shown === "1") {
        target.src = src.dataset.url;
        target.dataset.shown = "1";
        const ar = src.closest(".camcol")?.style.getPropertyValue("--ar");
        if (ar)
            target.closest(".zone-cam")?.style.setProperty("--ar", ar);
    }
}
/** Builds the camera columns (once per layout and language) and updates pictures, nozzle lights and the test. */
export function renderCams(s) {
    const cams = [...s.cameras].sort((a, b) => SIDE_ORDER[a.side] - SIDE_ORDER[b.side] || a.id - b.id);
    const key = `${currentLang()}|${s.config_rev}|${cams.map((c) => `${c.id}${c.side}`).join(",")}|${s.nozzles.map((n) => `${n.id}:${n.camera}:${n.x}:${n.w}`).join(",")}`;
    const box = $("cams");
    if (key !== built) {
        built = key;
        box.replaceChildren(...cams.map((c) => buildColumn(s, c.id, c.side)));
        box.style.setProperty("--cams", String(cams.length));
    }
    for (const c of cams) {
        startCamera(c.id);
        const img = byId(`cam-${c.id}`);
        const live = c.live && img?.dataset.shown === "1";
        if (img)
            img.hidden = !live; // a stale picture is hidden: the "no picture" text shows instead
        $(`camnone-${c.id}`).hidden = live;
        const simg = byId(`setup-cam-${c.id}`);
        const snone = byId(`setup-camnone-${c.id}`);
        const slive = c.live && simg?.dataset.shown === "1";
        if (simg)
            simg.hidden = !slive;
        if (snone)
            snone.hidden = Boolean(slive);
    }
    for (const n of s.nozzles) {
        const b = byId(`nozzle-${n.id}`);
        if (!b)
            continue;
        b.classList.toggle("open", n.open);
        b.classList.toggle("off-ch", !n.enabled || n.channel <= 0);
        const count = b.querySelector(".ncount");
        if (count)
            count.textContent = !n.enabled
                ? t("disabled")
                : n.channel > 0
                    ? n.sprays === 1
                        ? t("sprays_1")
                        : t("sprays", { n: n.sprays })
                    : t("not_wired");
    }
    const test = $("testmode");
    test.disabled = s.switched_on || !s.connected; // nozzle test only while spraying is off
    if (test.disabled)
        test.checked = false;
    $("testtile").classList.toggle("on", test.checked);
    $("testtile").classList.toggle("disabled", test.disabled);
    box.classList.toggle("testing", test.checked);
    $("testhint").hidden = !test.checked;
}
function buildColumn(s, cam, side) {
    const col = document.createElement("div");
    col.className = "camcol";
    const label = document.createElement("div");
    label.className = "camlabel";
    label.textContent = `${t("camera_n", { n: cam + 1 })} · ${t(`side_${side}`)}`;
    const frame = document.createElement("div");
    frame.className = "camframe";
    frame.setAttribute("aria-label", label.textContent);
    // The picture lies on top of the "no picture" text; showPicture() swaps in each new JPEG.
    const img = document.createElement("img");
    img.id = `cam-${cam}`;
    img.alt = "";
    const none = document.createElement("div");
    none.className = "camnone";
    none.id = `camnone-${cam}`;
    none.textContent = t("cam_none");
    frame.append(none, img);
    const row = document.createElement("div");
    row.className = "nozzlerow";
    const list = s.nozzles.filter((n) => n.camera === cam).sort((a, b) => a.x - b.x);
    // each nozzle as wide as the strip it sprays (equal widths until the strips are measured)
    row.style.gridTemplateColumns = list.map((n) => (list.every((m) => m.w > 0) ? `${n.w}fr` : "1fr")).join(" ");
    for (const n of list) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "nozzle";
        b.id = `nozzle-${n.id}`;
        b.setAttribute("aria-label", `${t("nozzles")} ${n.id}`);
        const lamp = document.createElement("span");
        lamp.className = "lamp";
        const nid = document.createElement("span");
        nid.className = "nid";
        nid.textContent = `N${n.id}`;
        const cnt = document.createElement("span");
        cnt.className = "ncount";
        b.append(lamp, nid, cnt);
        b.addEventListener("click", () => {
            if ($("testmode").checked)
                void send({ cmd: "test_nozzle", nozzle: n.id });
        });
        row.append(b);
    }
    col.append(label, frame, row);
    return col;
}
/** The Nozzle test switch: redraws the nozzles (outlined while testing) and the hint. */
export function initCameras() {
    $("testmode").addEventListener("change", () => {
        if (app.state)
            renderCams(app.state);
    });
}
