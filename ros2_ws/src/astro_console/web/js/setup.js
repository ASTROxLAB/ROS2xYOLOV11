// Setup page: rows and orange line on each camera picture, distance to the nozzles and valve channels.
// Save keeps everything on the tractor until Factory reset.
import { send } from "./api.js";
import { syncPreviewFrame } from "./cameras.js";
import { closeConfirm, confirmAction } from "./confirm.js";
import { currentLang, t } from "./i18n.js";
import { app } from "./state.js";
import { $, byId } from "./util.js";
const SIDE_ORDER = { left: 0, center: 1, right: 2 };
const LINE_MIN = 0.1;
const LINE_MAX = 0.95;
const DIST_MIN = 0.05;
const DIST_MAX = 5;
const MIN_ROW = 0.03; // narrowest row, part of the picture width
let draft = null;
let dirty = false;
let syncedRev = -1;
let camerasKey = "";
let tablesKey = "";
const measured = new Set(); // cameras whose distance was typed since the last sync
const round1 = (v) => Math.round(v * 10) / 10;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
function el(tag, cls = "", text = "") {
    const e = document.createElement(tag);
    if (cls)
        e.className = cls;
    if (text)
        e.textContent = text;
    return e;
}
function fromState(s) {
    const rows = new Map();
    for (const n of s.nozzles) {
        const row = rows.get(n.zone_id);
        if (row)
            row.nozzles.push(n.id);
        else
            rows.set(n.zone_id, { zone: n.zone_id, camera: n.camera, x: n.x, w: n.w, nozzles: [n.id] });
    }
    return {
        rows: [...rows.values()].sort((a, b) => a.zone - b.zone),
        nozzles: s.nozzles.map((n) => ({ id: n.id, zone: n.zone_id, channel: n.channel, enabled: n.enabled })),
        lines: s.lines.map((l) => ({ ...l })),
    };
}
function camRows(d, cam) {
    return d.rows.filter((r) => r.camera === cam).sort((a, b) => a.x - b.x);
}
function lineOf(d, cam) {
    return d.lines.find((l) => l.camera === cam);
}
function locked(s) {
    return s.switched_on || !s.connected;
}
// the orange line moved since the last save but the distance was not typed again
function needsMeasuring(s, l) {
    const saved = s.lines.find((x) => x.camera === l.camera);
    return !!saved && Math.abs(saved.y_ratio - l.y_ratio) > 0.002 && !measured.has(l.camera);
}
function check(d, s) {
    const imgW = s.image_width_px;
    for (const r of d.rows) {
        if (!(r.w >= MIN_ROW * imgW - 0.5))
            return t("err_row_narrow", { n: r.zone });
        if (!(r.x >= 0 && r.x + r.w <= imgW + 0.5))
            return t("err_row_bounds", { n: r.zone, w: Math.round(imgW) });
    }
    const channels = new Set();
    for (const n of d.nozzles) {
        if (n.channel <= 0)
            continue;
        if (channels.has(n.channel))
            return t("err_ch_dup", { n: n.id, ch: n.channel });
        channels.add(n.channel);
    }
    for (const l of d.lines) {
        const n = l.camera + 1;
        if (!(l.y_ratio >= LINE_MIN && l.y_ratio <= LINE_MAX))
            return t("err_line", { n });
        if (!(l.distance_m >= DIST_MIN && l.distance_m <= DIST_MAX))
            return t("err_dist", { n, min: DIST_MIN, max: DIST_MAX });
        if (l.distance_m <= s.spray_length_m / 2)
            return t("err_dist_short", { n, d: (s.spray_length_m / 2).toFixed(2) });
    }
    return "";
}
// camera cards
function buildCameras(s, d) {
    const cams = [...s.cameras].sort((a, b) => SIDE_ORDER[a.side] - SIDE_ORDER[b.side] || a.id - b.id);
    const key = `${currentLang()}|${cams.map((c) => `${c.id}${c.side}`).join(",")}|${d.rows.map((r) => `${r.zone}:${r.camera}:${r.nozzles}`).join(",")}`;
    if (key === camerasKey)
        return;
    camerasKey = key;
    const wrap = $("setup-previews");
    wrap.style.setProperty("--cams", String(cams.length));
    wrap.replaceChildren(...cams.map((c) => cameraCard(c.id, c.side, camRows(d, c.id))));
}
function cameraCard(cam, side, rows) {
    const head = el("div", "zone-head");
    const split = el("button", "btn small", t("setup_split"));
    split.type = "button";
    split.dataset.lockable = "";
    split.addEventListener("click", () => splitEvenly(cam));
    head.append(el("span", "zone-title", `${t("camera_n", { n: cam + 1 })} · ${t(`side_${side}`)}`), split);
    const frame = el("div", "zone-cam");
    frame.id = `setup-frame-${cam}`;
    const none = el("div", "camnone", t("cam_none"));
    none.id = `setup-camnone-${cam}`;
    const img = el("img");
    img.id = `setup-cam-${cam}`;
    img.alt = "";
    img.hidden = true;
    const overlay = el("div", "zone-overlay"); // bands and lines, clipped to the picture
    overlay.id = `setup-overlay-${cam}`;
    const grips = el("div", "zone-grips"); // handles, may stick out of the picture
    rows.forEach((r, i) => {
        const band = el("div", `zone-band band-${i % 6}`);
        band.id = `setup-band-${r.zone}`;
        band.append(el("span", "zone-tag", t("setup_row_n", { n: r.zone })), el("span", "zone-sub", r.nozzles.map((n) => `N${n}`).join(" + ")));
        overlay.append(band);
    });
    for (let i = 0; i <= rows.length; i++) {
        const divider = el("div", "zone-divider");
        divider.id = `setup-divider-${cam}-${i}`;
        overlay.append(divider);
        const handle = el("button", "zone-handle");
        handle.type = "button";
        handle.id = `setup-handle-${cam}-${i}`;
        handle.dataset.lockable = "";
        handle.setAttribute("role", "slider");
        handle.setAttribute("aria-label", t("setup_border", { n: i + 1 }));
        dragBorder(handle, cam, i);
        grips.append(handle);
    }
    overlay.append(el("div", "zone-line"));
    const knob = el("button", "zone-line-knob");
    knob.type = "button";
    knob.id = `setup-line-${cam}`;
    knob.dataset.lockable = "";
    knob.setAttribute("role", "slider");
    knob.setAttribute("aria-orientation", "vertical");
    knob.setAttribute("aria-label", t("setup_line"));
    dragLine(knob, cam);
    grips.append(knob);
    frame.append(none, img, overlay, grips);
    syncPreviewFrame(cam, img);
    const dist = el("label", "zone-dist");
    const input = el("input", "field num");
    input.type = "number";
    input.id = `setup-dist-${cam}`;
    input.min = String(DIST_MIN);
    input.max = String(DIST_MAX);
    input.step = "0.01";
    input.dataset.lockable = "";
    input.addEventListener("input", () => {
        const l = draft && lineOf(draft, cam);
        if (!l)
            return;
        l.distance_m = Number(input.value);
        measured.add(cam);
        edited();
    });
    dist.append(el("span", "", t("setup_dist")), input, el("span", "", t("unit_m")));
    const note = el("p", "hint zone-note");
    note.id = `setup-dist-note-${cam}`;
    const col = el("div", "zone-col");
    col.append(head, frame, dist, note);
    return col;
}
// dragging
function follow(target, onMove) {
    target.addEventListener("pointerdown", (e) => {
        if (target.disabled)
            return;
        e.preventDefault();
        target.setPointerCapture(e.pointerId);
        const stop = () => {
            target.removeEventListener("pointermove", onMove);
            target.removeEventListener("pointerup", stop);
            target.removeEventListener("pointercancel", stop);
        };
        target.addEventListener("pointermove", onMove);
        target.addEventListener("pointerup", stop);
        target.addEventListener("pointercancel", stop);
    });
}
function overlayBox(cam) {
    return $(`setup-overlay-${cam}`).getBoundingClientRect();
}
const isRotated = () => document.documentElement.dataset.rotate === "landscape";
function dragBorder(handle, cam, i) {
    follow(handle, (e) => {
        const box = overlayBox(cam);
        const ratio = isRotated() ? (e.clientY - box.top) / box.height : (e.clientX - box.left) / box.width;
        moveBorder(cam, i, ratio * (app.state?.image_width_px ?? 1280));
    });
    handle.addEventListener("keydown", (e) => {
        const step = (e.shiftKey ? 0.05 : 0.005) * (app.state?.image_width_px ?? 1280);
        if (e.key === "ArrowLeft")
            moveBorder(cam, i, borderAt(cam, i) - step);
        else if (e.key === "ArrowRight")
            moveBorder(cam, i, borderAt(cam, i) + step);
        else
            return;
        e.preventDefault();
    });
}
function dragLine(knob, cam) {
    follow(knob, (e) => {
        const box = overlayBox(cam);
        const ratio = isRotated() ? (box.right - e.clientX) / box.width : (e.clientY - box.top) / box.height;
        moveLine(cam, ratio);
    });
    knob.addEventListener("keydown", (e) => {
        const l = draft && lineOf(draft, cam);
        if (!l)
            return;
        const step = e.shiftKey ? 0.02 : 0.005;
        if (e.key === "ArrowUp")
            moveLine(cam, l.y_ratio - step);
        else if (e.key === "ArrowDown")
            moveLine(cam, l.y_ratio + step);
        else
            return;
        e.preventDefault();
    });
}
// border i: 0 = left edge, rows.length = right edge, otherwise between row i-1 and row i
function borderAt(cam, i) {
    const rows = draft ? camRows(draft, cam) : [];
    if (rows.length === 0)
        return 0;
    if (i === 0)
        return rows[0].x;
    if (i === rows.length)
        return rows[i - 1].x + rows[i - 1].w;
    return (rows[i - 1].x + rows[i - 1].w + rows[i].x) / 2;
}
function moveBorder(cam, i, px) {
    const s = app.state;
    if (!s || !draft || locked(s))
        return;
    const rows = camRows(draft, cam);
    const min = MIN_ROW * s.image_width_px;
    const lo = i === 0 ? 0 : rows[i - 1].x + min;
    const hi = i === rows.length ? s.image_width_px : rows[i].x + rows[i].w - min;
    const v = round1(clamp(px, lo, Math.max(lo, hi)));
    if (i > 0)
        rows[i - 1].w = round1(v - rows[i - 1].x);
    if (i < rows.length) {
        const end = rows[i].x + rows[i].w;
        rows[i].x = v;
        rows[i].w = round1(end - v);
    }
    edited();
}
function moveLine(cam, ratio) {
    const s = app.state;
    const l = draft && lineOf(draft, cam);
    if (!s || !l || locked(s))
        return;
    l.y_ratio = Math.round(clamp(ratio, LINE_MIN, LINE_MAX) * 1000) / 1000;
    measured.delete(cam); // a distance typed before this was for the old line
    edited();
}
function splitEvenly(cam) {
    const s = app.state;
    if (!s || !draft || locked(s))
        return;
    const rows = camRows(draft, cam);
    const step = s.image_width_px / rows.length;
    rows.forEach((r, i) => {
        r.x = round1(i * step);
        r.w = round1((i === rows.length - 1 ? s.image_width_px : (i + 1) * step) - r.x);
    });
    edited();
}
// tables
function cell(label, child) {
    const td = el("td");
    td.dataset.label = label;
    td.append(child);
    return td;
}
function nozzleRow(n, d, s) {
    const row = d.rows.find((r) => r.zone === n.zone);
    const where = row ? `${t("setup_row_n", { n: row.zone })} · ${t("camera_n", { n: row.camera + 1 })}` : "-";
    const channel = el("select", "field");
    channel.dataset.lockable = "";
    channel.append(el("option", "", t("setup_ch_none")));
    channel.options[0].value = "0";
    for (let ch = 1; ch <= s.max_channels; ch++) {
        const opt = el("option", "", t("setup_ch_n", { n: ch }));
        opt.value = String(ch);
        channel.append(opt);
    }
    channel.value = String(n.channel);
    channel.addEventListener("change", () => {
        n.channel = Number(channel.value);
        edited();
    });
    const toggle = el("label", "mini-toggle");
    const on = el("input");
    on.type = "checkbox";
    on.checked = n.enabled;
    on.dataset.lockable = "";
    on.setAttribute("aria-label", `${t("setup_col_enabled")} N${n.id}`);
    on.addEventListener("change", () => {
        n.enabled = on.checked;
        edited();
    });
    toggle.append(on);
    const test = el("button", "btn small", t("setup_test_btn"));
    test.type = "button";
    test.dataset.testId = String(n.id);
    test.addEventListener("click", () => void send({ cmd: "test_nozzle", nozzle: n.id }));
    const tr = el("tr");
    tr.append(cell(t("setup_col_nozzle"), el("strong", "", `N${n.id}`)), cell(t("setup_col_row"), el("span", "", where)), cell(t("setup_col_channel"), channel), cell(t("setup_col_enabled"), toggle), cell(t("setup_test_btn"), test));
    return tr;
}
function numberField(id, min, max, onInput) {
    const input = el("input", "field num");
    input.type = "number";
    input.id = id;
    input.min = String(min);
    input.max = String(max);
    input.step = "0.1";
    input.dataset.lockable = "";
    input.addEventListener("input", () => onInput(Number(input.value)));
    return input;
}
function numbersRow(r, s) {
    const set = (fn) => {
        fn();
        edited();
    };
    const tr = el("tr");
    tr.append(cell(t("setup_col_row"), el("strong", "", t("setup_row_n", { n: r.zone }))), cell(t("setup_col_camera"), el("span", "", t("camera_n", { n: r.camera + 1 }))), cell(t("setup_col_start"), numberField(`setup-num-x-${r.zone}`, 0, s.image_width_px, (v) => set(() => (r.x = v)))), cell(t("setup_col_width"), numberField(`setup-num-w-${r.zone}`, 1, s.image_width_px, (v) => set(() => (r.w = v)))));
    return tr;
}
function lineNumber(cam) {
    const label = el("label");
    const input = numberField(`setup-num-line-${cam}`, LINE_MIN * 100, LINE_MAX * 100, (v) => {
        const l = draft && lineOf(draft, cam);
        if (!l)
            return;
        l.y_ratio = v / 100;
        measured.delete(cam);
        edited();
    });
    label.append(el("span", "", `${t("camera_n", { n: cam + 1 })} · ${t("setup_line_pct")}`), input);
    return label;
}
function buildTables(s, d) {
    const key = `${currentLang()}|${syncedRev}|${s.max_channels}`;
    if (key === tablesKey)
        return;
    tablesKey = key;
    $("setup-rows").replaceChildren(...[...d.nozzles].sort((a, b) => a.id - b.id).map((n) => nozzleRow(n, d, s)));
    $("setup-numbers").replaceChildren(...d.rows.map((r) => numbersRow(r, s)));
    $("setup-line-numbers").replaceChildren(...d.lines.map((l) => lineNumber(l.camera)));
}
// drawing
function setValue(id, v) {
    const input = byId(id);
    if (input && document.activeElement !== input)
        input.value = String(v);
}
function updateView(s, d) {
    const isLocked = locked(s);
    const imgW = s.image_width_px;
    const pct = (v) => `${((clamp(v, 0, imgW) / imgW) * 100).toFixed(2)}%`;
    const open = new Set(s.nozzles.filter((n) => n.open).map((n) => n.id));
    for (const c of s.cameras) {
        const l = lineOf(d, c.id);
        const frame = byId(`setup-frame-${c.id}`);
        if (!l || !frame)
            continue;
        frame.style.setProperty("--line-y", `${(l.y_ratio * 100).toFixed(2)}%`);
        const rows = camRows(d, c.id);
        for (const r of rows) {
            const band = byId(`setup-band-${r.zone}`);
            if (!band)
                continue;
            band.style.left = pct(r.x);
            band.style.width = pct(r.w);
            const nozzles = d.nozzles.filter((n) => n.zone === r.zone);
            band.classList.toggle("off", nozzles.every((n) => !n.enabled || n.channel <= 0));
            band.classList.toggle("open", !dirty && r.nozzles.some((id) => open.has(id)));
        }
        for (let i = 0; i <= rows.length; i++) {
            const x = borderAt(c.id, i);
            const divider = byId(`setup-divider-${c.id}-${i}`);
            const handle = byId(`setup-handle-${c.id}-${i}`);
            if (divider)
                divider.style.left = pct(x);
            if (handle) {
                handle.style.left = pct(x);
                handle.setAttribute("aria-valuenow", String(Math.round(x)));
                handle.setAttribute("aria-valuemin", "0");
                handle.setAttribute("aria-valuemax", String(Math.round(imgW)));
            }
        }
        const knob = byId(`setup-line-${c.id}`);
        if (knob && rows.length) {
            const mid = rows[Math.floor(rows.length / 2)];
            knob.style.left = pct(mid.x + mid.w / 2);
            knob.setAttribute("aria-valuenow", String(Math.round(l.y_ratio * 100)));
            knob.setAttribute("aria-valuemin", String(LINE_MIN * 100));
            knob.setAttribute("aria-valuemax", String(LINE_MAX * 100));
        }
        setValue(`setup-dist-${c.id}`, l.distance_m);
        const note = byId(`setup-dist-note-${c.id}`);
        if (note) {
            const warn = needsMeasuring(s, l);
            note.textContent = t(warn ? "setup_dist_check" : "setup_dist_hint");
            note.classList.toggle("warn", warn);
        }
    }
    for (const r of d.rows) {
        setValue(`setup-num-x-${r.zone}`, r.x);
        setValue(`setup-num-w-${r.zone}`, r.w);
    }
    for (const l of d.lines)
        setValue(`setup-num-line-${l.camera}`, Math.round(l.y_ratio * 1000) / 10);
    const view = $("view-setup");
    for (const c of view.querySelectorAll("[data-lockable]"))
        c.disabled = isLocked;
    for (const b of view.querySelectorAll("[data-test-id]")) {
        const n = d.nozzles.find((x) => x.id === Number(b.dataset.testId));
        b.disabled = isLocked || dirty || !n || !n.enabled || n.channel <= 0;
    }
    const st = s.settings;
    const status = $("setup-status");
    status.textContent =
        st.source === "saved"
            ? t("setup_saved_at", { at: st.saved_at ?? "" })
            : st.source === "factory"
                ? t("setup_factory")
                : t("setup_not_saved");
    status.className = `pill ${st.source === "saved" ? "ok" : st.source === "unsaved" ? "warn" : "neutral"}`;
    $("setup-unsaved").hidden = !dirty;
    $("setup-lock").hidden = !s.switched_on;
    const warning = $("setup-warning");
    warning.textContent = st.warning || (st.can_save ? "" : t("setup_cannot_save"));
    warning.hidden = !warning.textContent;
    const err = check(d, s);
    const errBox = $("setup-error");
    errBox.textContent = err || (s.diag_message.includes("rejected") ? s.diag_message : "");
    errBox.hidden = !errBox.textContent;
    $("setup-save").disabled = isLocked || !dirty || Boolean(err);
    $("setup-discard").disabled = !dirty;
    $("setup-reset").disabled = isLocked;
    if (s.switched_on) {
        closeConfirm("reset_config");
        closeConfirm("save_line");
    }
}
function edited() {
    dirty = true;
    if (app.state && draft)
        updateView(app.state, draft);
}
export function renderSetup(s) {
    if (!dirty && (!draft || syncedRev !== s.config_rev)) {
        draft = fromState(s);
        syncedRev = s.config_rev;
        measured.clear();
        tablesKey = "";
    }
    if (!draft)
        return;
    buildCameras(s, draft);
    buildTables(s, draft);
    updateView(s, draft);
}
async function save() {
    const s = app.state;
    const d = draft;
    if (!s || !d || locked(s) || check(d, s))
        return;
    const unmeasured = d.lines.find((l) => needsMeasuring(s, l));
    if (unmeasured) {
        const yes = await confirmAction({
            tag: "save_line",
            title: t("setup_confirm_dist_title"),
            text: t("setup_confirm_dist_text", { n: unmeasured.camera + 1, d: unmeasured.distance_m.toFixed(2) }),
            yes: t("setup_confirm_dist_yes"),
            no: t("setup_confirm_dist_no"),
            focus: "no",
            icon: "i-alert",
        });
        if (!yes) {
            byId(`setup-dist-${unmeasured.camera}`)?.focus();
            return;
        }
    }
    const ok = await send({
        cmd: "save_setup",
        rows: d.rows.map((r) => ({ zone_id: r.zone, x: r.x, w: r.w })),
        nozzles: d.nozzles.map((n) => ({ id: n.id, channel: n.channel, enabled: n.enabled })),
        lines: d.lines,
    });
    if (ok) {
        dirty = false;
        syncedRev = -1; // take the tractor's values on the next update
    }
}
export function initSetup() {
    $("setup-save").addEventListener("click", () => void save());
    $("setup-discard").addEventListener("click", () => {
        dirty = false;
        draft = null;
        if (app.state)
            renderSetup(app.state);
    });
    $("setup-reset").addEventListener("click", async () => {
        const yes = await confirmAction({
            tag: "reset_config",
            title: t("setup_confirm_reset_title"),
            text: t("setup_confirm_reset_text"),
            yes: t("setup_confirm_reset_yes"),
            no: t("confirm_no"),
            focus: "no",
            icon: "i-reset",
        });
        if (yes && (await send({ cmd: "reset_config" }))) {
            dirty = false;
            syncedRev = -1;
        }
    });
}
