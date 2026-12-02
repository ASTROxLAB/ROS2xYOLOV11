// Run page cameras: one column per camera with its picture and nozzle lights, plus the Nozzle test switch.
import { send } from "./api.js";
import { currentLang, t } from "./i18n.js";
import { app } from "./state.js";
import { $, byId, sleep } from "./util.js";
const SIDE_ORDER = { left: 0, center: 1, right: 2 };
const FRAME_WAIT_MS = 5000; // a picture comes within about 1 s: longer = the Wi-Fi dropped, ask again
const started = new Set();
let built = ""; // camera layout + language the columns were last built for
function camerasWanted() {
    return !document.hidden && (!$("view-run").hidden || !$("view-setup").hidden);
}
// ask for the next picture only after the last one arrived, so slow Wi-Fi never builds up delay
function startCamera(cam) {
    if (started.has(cam))
        return;
    started.add(cam);
    void (async () => {
        let after = 0;
        for (;;) {
            while (!camerasWanted())
                await sleep(300); // hidden tab or other page: free the connection for commands
            const stop = new AbortController();
            const timer = window.setTimeout(() => stop.abort(), FRAME_WAIT_MS);
            try {
                const r = await fetch(`/frame.jpg?cam=${cam}&after=${after}`, { cache: "no-store", signal: stop.signal });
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
            finally {
                clearTimeout(timer);
            }
        }
    })();
}
// load the picture off-screen first, then swap it in (no flicker)
async function showPicture(cam, url) {
    const next = new Image();
    // load, not decode(): decode() can hang in some browsers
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
    // same frame on the Setup page, no second stream
    const simg = byId(`setup-cam-${cam}`);
    if (simg) {
        simg.src = url;
        simg.dataset.shown = "1";
        simg.closest(".zone-cam")?.style.setProperty("--ar", ar);
    }
    if (before)
        setTimeout(() => URL.revokeObjectURL(before), 1000);
}
// latest frame into a new Setup preview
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
// columns are rebuilt only when the layout or the language changes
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
        // "12 sprays" on a wide tile, just "12" on a narrow one (css/run.css picks)
        const full = b.querySelector(".nfull");
        if (full)
            full.textContent = !n.enabled
                ? t("disabled")
                : n.channel > 0
                    ? n.sprays === 1
                        ? t("sprays_1")
                        : t("sprays", { n: n.sprays })
                    : t("not_wired");
        const num = b.querySelector(".nnum");
        if (num)
            num.textContent = n.enabled && n.channel > 0 ? String(n.sprays) : "–";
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
    // the picture covers the "no picture" text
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
        const full = document.createElement("span");
        full.className = "nfull";
        const num = document.createElement("span");
        num.className = "nnum";
        cnt.append(full, num);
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
// Nozzle test switch
export function initCameras() {
    $("testmode").addEventListener("change", () => {
        if (app.state)
            renderCams(app.state);
    });
}
