// Setup page: Solenoid Channel Mapping (up to 24 channels -> /sprayer/config/solenoid_map) and
// Nozzle Zone Configuration (up to 24 strips -> /sprayer/config/nozzle_zones), with a live visual
// overlay on each camera picture. Editing is locked while spraying is switched on.
import { send } from "./api.js";
import { syncPreviewFrame } from "./cameras.js";
import { closeConfirm, confirmAction } from "./confirm.js";
import { currentLang, t } from "./i18n.js";
import { app } from "./state.js";
import { $, byId, icon } from "./util.js";
const SIDE_ORDER = { left: 0, center: 1, right: 2 };
let draft = [];
let dirty = false;
let syncedRev = -1;
let builtLang = "";
let builtPreviewCams = "";
function cloneFromState(s) {
    return s.nozzles.map((n) => ({
        id: n.id,
        zone_id: n.zone_id,
        camera: n.camera,
        channel: n.channel,
        x: round1(n.x),
        w: round1(n.w),
        enabled: n.enabled,
    }));
}
function round1(v) {
    return Math.round(v * 10) / 10;
}
/** Validates the draft using the exact rules enforced by astro_sprayer::validateNozzles. */
function validateDraft(list, s) {
    const max = s.max_channels || 24;
    const imgW = s.image_width_px || 1280;
    if (list.length === 0)
        return t("err_empty");
    if (list.length > max)
        return t("err_max", { max });
    const ids = new Set();
    const channels = new Set();
    for (const n of list) {
        if (!Number.isInteger(n.id) || n.id < 1 || n.id > max)
            return t("err_nid_range", { n: n.id, max });
        if (ids.has(n.id))
            return t("err_nid_dup", { n: n.id });
        ids.add(n.id);
        if (!Number.isInteger(n.zone_id) || n.zone_id < 0 || n.zone_id > 255)
            return t("err_zid_range", { n: n.id });
        if (!Number.isFinite(n.w) || n.w <= 0)
            return t("err_width", { n: n.id });
        if (!Number.isFinite(n.x) || n.x < 0 || n.x + n.w > imgW + 0.5)
            return t("err_bounds", { n: n.id, w: Math.round(imgW) });
        if (!Number.isInteger(n.channel) || n.channel < 0 || n.channel > max)
            return t("err_ch_range", { n: n.id, max });
        if (n.channel > 0) {
            if (channels.has(n.channel))
                return t("err_ch_dup", { n: n.id, ch: n.channel });
            channels.add(n.channel);
        }
    }
    return "";
}
/** Builds the camera preview cards (once per camera layout / language). */
function ensurePreviews(s) {
    const cams = [...s.cameras].sort((a, b) => SIDE_ORDER[a.side] - SIDE_ORDER[b.side] || a.id - b.id);
    const key = `${currentLang()}|${cams.map((c) => `${c.id}${c.side}`).join(",")}`;
    if (key === builtPreviewCams)
        return;
    builtPreviewCams = key;
    const wrap = $("setup-previews");
    wrap.style.setProperty("--cams", String(cams.length));
    wrap.replaceChildren(...cams.map((c) => {
        const col = document.createElement("div");
        col.className = "zone-col";
        const head = document.createElement("div");
        head.className = "zone-head";
        const title = document.createElement("span");
        title.className = "zone-title";
        title.textContent = `${t("camera_n", { n: c.id + 1 })} · ${t(`side_${c.side}`)}`;
        const splitBtn = document.createElement("button");
        splitBtn.type = "button";
        splitBtn.className = "btn small";
        splitBtn.dataset.splitCam = String(c.id);
        splitBtn.textContent = t("setup_split");
        splitBtn.addEventListener("click", () => splitCameraEvenly(c.id));
        head.append(title, splitBtn);
        const frame = document.createElement("div");
        frame.className = "zone-cam";
        const none = document.createElement("div");
        none.className = "camnone";
        none.id = `setup-camnone-${c.id}`;
        none.textContent = t("cam_none");
        const img = document.createElement("img");
        img.id = `setup-cam-${c.id}`;
        img.alt = "";
        img.hidden = true;
        const overlay = document.createElement("div");
        overlay.className = "zone-overlay";
        overlay.id = `setup-overlay-${c.id}`;
        frame.append(none, img, overlay);
        syncPreviewFrame(c.id, img);
        const axis = document.createElement("div");
        axis.className = "zone-axis";
        const a0 = document.createElement("span");
        a0.textContent = "0 px";
        const am = document.createElement("span");
        am.id = `setup-axismid-${c.id}`;
        const a1 = document.createElement("span");
        a1.id = `setup-axismax-${c.id}`;
        axis.append(a0, am, a1);
        col.append(head, frame, axis);
        return col;
    }));
}
/** Redraws the proportional zone bands on every camera preview from the current draft. */
function renderOverlays(s) {
    const imgW = s.image_width_px || 1280;
    const openById = new Map(s.nozzles.map((n) => [n.id, n.open]));
    for (const c of s.cameras) {
        const overlay = byId(`setup-overlay-${c.id}`);
        if (!overlay)
            continue;
        const mid = byId(`setup-axismid-${c.id}`);
        const max = byId(`setup-axismax-${c.id}`);
        if (mid)
            mid.textContent = `${Math.round(imgW / 2)} px`;
        if (max)
            max.textContent = `${Math.round(imgW)} px`;
        const list = draft
            .map((n, idx) => ({ n, idx }))
            .filter((x) => x.n.camera === c.id)
            .sort((a, b) => a.n.x - b.n.x || a.n.id - b.n.id);
        overlay.replaceChildren(...list.map(({ n, idx }) => {
            const band = document.createElement("div");
            const bad = !Number.isFinite(n.x) || !Number.isFinite(n.w) || n.w <= 0 || n.x < 0 || n.x + n.w > imgW + 0.5;
            const off = !n.enabled || n.channel <= 0;
            const open = !dirty && Boolean(openById.get(n.id));
            band.className = `zone-band band-${idx % 6}${off ? " off" : ""}${bad ? " bad" : ""}${open ? " open" : ""}`;
            const leftPct = Math.max(0, Math.min(100, (n.x / imgW) * 100));
            const widthPct = Math.max(0, Math.min(100 - leftPct, (n.w / imgW) * 100));
            band.style.left = `${leftPct.toFixed(2)}%`;
            band.style.width = `${widthPct.toFixed(2)}%`;
            const tag = document.createElement("span");
            tag.className = "zone-tag";
            tag.textContent = `N${n.id}`;
            const sub = document.createElement("span");
            sub.className = "zone-sub";
            sub.textContent = `Z${n.zone_id} · ${n.channel > 0 ? `CH${n.channel}` : "—"}`;
            band.append(tag, sub);
            return band;
        }));
    }
}
/** Rebuilds the editable nozzle rows table from `draft`. */
function rebuildTable(s) {
    const locked = s.switched_on || !s.connected;
    const max = s.max_channels || 24;
    const imgW = s.image_width_px || 1280;
    const tbody = $("setup-rows");
    tbody.replaceChildren(...draft.map((n, idx) => {
        const tr = document.createElement("tr");
        tr.className = !n.enabled || n.channel <= 0 ? "row-off" : "";
        // Nozzle ID (1..24)
        const tdId = document.createElement("td");
        tdId.dataset.label = t("setup_col_nozzle");
        const inId = numInput(n.id, 1, max, 1, locked, (v) => {
            draft[idx].id = Math.round(v);
            onDraftEdit();
        });
        inId.classList.add("w-sm");
        tdId.append(inId);
        // Camera selector
        const tdCam = document.createElement("td");
        tdCam.dataset.label = t("setup_col_camera");
        const selCam = document.createElement("select");
        selCam.className = "field";
        selCam.disabled = locked;
        for (const c of s.cameras) {
            const opt = document.createElement("option");
            opt.value = String(c.id);
            opt.textContent = `${t("camera_n", { n: c.id + 1 })} (${t(`side_${c.side}`)})`;
            if (c.id === n.camera)
                opt.selected = true;
            selCam.append(opt);
        }
        selCam.addEventListener("change", () => {
            draft[idx].camera = Number(selCam.value);
            onDraftEdit();
        });
        tdCam.append(selCam);
        // Zone ID (0..255)
        const tdZone = document.createElement("td");
        tdZone.dataset.label = t("setup_col_zone");
        const inZone = numInput(n.zone_id, 0, 255, 1, locked, (v) => {
            draft[idx].zone_id = Math.round(v);
            onDraftEdit();
        });
        inZone.classList.add("w-sm");
        tdZone.append(inZone);
        // Start X (px)
        const tdX = document.createElement("td");
        tdX.dataset.label = t("setup_col_start");
        const inX = numInput(n.x, 0, imgW, 0.5, locked, (v) => {
            draft[idx].x = v;
            onDraftEdit();
        });
        tdX.append(inX);
        // Width (px)
        const tdW = document.createElement("td");
        tdW.dataset.label = t("setup_col_width");
        const inW = numInput(n.w, 1, imgW, 0.5, locked, (v) => {
            draft[idx].w = v;
            onDraftEdit();
        });
        tdW.append(inW);
        // Solenoid Channel (0 = not wired, 1..24)
        const tdCh = document.createElement("td");
        tdCh.dataset.label = t("setup_col_channel");
        const selCh = document.createElement("select");
        selCh.className = "field";
        selCh.disabled = locked;
        const opt0 = document.createElement("option");
        opt0.value = "0";
        opt0.textContent = t("setup_ch_none");
        if (n.channel === 0)
            opt0.selected = true;
        selCh.append(opt0);
        for (let ch = 1; ch <= max; ch++) {
            const opt = document.createElement("option");
            opt.value = String(ch);
            opt.textContent = t("setup_ch_n", { n: ch });
            if (ch === n.channel)
                opt.selected = true;
            selCh.append(opt);
        }
        selCh.addEventListener("change", () => {
            draft[idx].channel = Number(selCh.value);
            tr.className = !draft[idx].enabled || draft[idx].channel <= 0 ? "row-off" : "";
            onDraftEdit();
        });
        tdCh.append(selCh);
        // Enabled toggle
        const tdEn = document.createElement("td");
        tdEn.dataset.label = t("setup_col_enabled");
        const toggle = document.createElement("label");
        toggle.className = "mini-toggle";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.checked = n.enabled;
        cb.disabled = locked;
        cb.setAttribute("aria-label", `${t("setup_col_enabled")} N${n.id}`);
        cb.addEventListener("change", () => {
            draft[idx].enabled = cb.checked;
            tr.className = !draft[idx].enabled || draft[idx].channel <= 0 ? "row-off" : "";
            onDraftEdit();
        });
        toggle.append(cb);
        tdEn.append(toggle);
        // Row actions: Test + Remove
        const tdAct = document.createElement("td");
        tdAct.dataset.label = t("setup_col_actions");
        tdAct.className = "row-actions";
        const testBtn = document.createElement("button");
        testBtn.type = "button";
        testBtn.className = "btn small";
        testBtn.dataset.testIdx = String(idx);
        testBtn.textContent = t("setup_test_btn");
        testBtn.disabled = locked || dirty || !n.enabled || n.channel <= 0;
        testBtn.addEventListener("click", () => void send({ cmd: "test_nozzle", nozzle: draft[idx].id }));
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn small danger icon-btn";
        delBtn.dataset.del = "1";
        delBtn.disabled = locked || draft.length <= 1;
        delBtn.title = t("setup_remove_btn");
        delBtn.setAttribute("aria-label", `${t("setup_remove_btn")} N${n.id}`);
        delBtn.append(icon("i-trash"));
        delBtn.addEventListener("click", () => {
            if (draft.length <= 1)
                return;
            draft.splice(idx, 1);
            dirty = true;
            if (app.state) {
                rebuildTable(app.state);
                updateSetupControls(app.state);
            }
        });
        tdAct.append(testBtn, delBtn);
        tr.append(tdId, tdCam, tdZone, tdX, tdW, tdCh, tdEn, tdAct);
        return tr;
    }));
}
function numInput(value, min, max, step, disabled, onChange) {
    const inp = document.createElement("input");
    inp.type = "number";
    inp.className = "field num";
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    inp.value = String(value);
    inp.disabled = disabled;
    inp.addEventListener("input", () => {
        const v = inp.value.trim() === "" ? Number.NaN : Number(inp.value);
        onChange(Number.isFinite(v) ? v : Number.NaN);
    });
    return inp;
}
function onDraftEdit() {
    dirty = true;
    if (app.state)
        updateSetupControls(app.state);
}
function splitCameraEvenly(cam) {
    const s = app.state;
    if (!s || s.switched_on || !s.connected)
        return;
    const list = draft.filter((n) => n.camera === cam).sort((a, b) => a.x - b.x || a.id - b.id);
    if (list.length === 0)
        return;
    const imgW = s.image_width_px || 1280;
    const step = imgW / list.length;
    for (let i = 0; i < list.length; i++) {
        const start = round1(i * step);
        const end = i === list.length - 1 ? round1(imgW) : round1((i + 1) * step);
        list[i].x = start;
        list[i].w = round1(end - start);
    }
    dirty = true;
    rebuildTable(s);
    updateSetupControls(s);
}
function addNozzle() {
    const s = app.state;
    if (!s || s.switched_on || !s.connected)
        return;
    const max = s.max_channels || 24;
    if (draft.length >= max)
        return;
    const usedIds = new Set(draft.map((n) => n.id));
    const usedCh = new Set(draft.map((n) => n.channel));
    let nextId = 1;
    while (usedIds.has(nextId) && nextId <= max)
        nextId++;
    let nextCh = 1;
    while (usedCh.has(nextCh) && nextCh <= max)
        nextCh++;
    if (nextCh > max)
        nextCh = 0;
    // Pick the camera with the fewest nozzles so dual-camera tractors stay balanced.
    const counts = new Map(s.cameras.map((c) => [c.id, 0]));
    for (const n of draft)
        counts.set(n.camera, (counts.get(n.camera) ?? 0) + 1);
    let cam = s.cameras[0]?.id ?? 0;
    for (const [cid, cnt] of counts)
        if (cnt < (counts.get(cam) ?? 0))
            cam = cid;
    const imgW = s.image_width_px || 1280;
    const camNozzles = draft.filter((n) => n.camera === cam);
    let x = 0;
    let w = round1(imgW);
    if (camNozzles.length > 0) {
        const end = Math.max(...camNozzles.map((n) => n.x + n.w));
        if (imgW - end >= 10) {
            x = round1(end);
            w = round1(imgW - end);
        }
        else {
            const wide = camNozzles.reduce((a, b) => (b.w > a.w ? b : a));
            const half = round1(wide.w / 2);
            wide.w = round1(wide.w - half);
            x = round1(wide.x + wide.w);
            w = half;
        }
    }
    draft.push({
        id: nextId,
        zone_id: nextId,
        camera: cam,
        channel: nextCh,
        x,
        w,
        enabled: nextCh > 0,
    });
    dirty = true;
    rebuildTable(s);
    updateSetupControls(s);
}
/** Updates validation message, buttons, overlays and lock indicators without recreating inputs. */
function updateSetupControls(s) {
    const locked = s.switched_on || !s.connected;
    const err = validateDraft(draft, s);
    $("setup-meta").textContent = t("setup_meta", {
        n: draft.length,
        max: s.max_channels || 24,
        w: Math.round(s.image_width_px || 1280),
        src: t(s.config_source === "profile" ? "setup_src_profile" : "setup_src_app"),
    });
    $("setup-zones-hint").textContent = t("setup_zones_hint", { w: Math.round(s.image_width_px || 1280) });
    $("setup-lock").hidden = !s.switched_on;
    $("setup-unsaved").hidden = !dirty;
    const errBox = $("setup-error");
    const serverLayoutErr = s.diag_message.includes("rejected") ? s.diag_message : "";
    errBox.textContent = err || serverLayoutErr;
    errBox.hidden = !errBox.textContent;
    $("setup-add").disabled = locked || draft.length >= (s.max_channels || 24);
    $("setup-apply").disabled = locked || !dirty || Boolean(err);
    $("setup-discard").disabled = !dirty;
    $("setup-reset").disabled = locked;
    for (const el of document.querySelectorAll("#setup-rows input, #setup-rows select"))
        el.disabled = locked;
    for (const b of document.querySelectorAll("[data-del]"))
        b.disabled = locked || draft.length <= 1;
    for (const b of document.querySelectorAll("[data-split-cam]"))
        b.disabled = locked;
    for (const b of document.querySelectorAll("[data-test-idx]")) {
        const idx = Number(b.dataset.testIdx);
        const n = draft[idx];
        b.disabled = locked || dirty || !n || !n.enabled || n.channel <= 0;
    }
    if (s.switched_on)
        closeConfirm("reset_config");
    renderOverlays(s);
}
export function renderSetup(s) {
    const lang = currentLang();
    ensurePreviews(s);
    let mustRebuild = false;
    if (!dirty && (syncedRev !== s.config_rev || draft.length === 0)) {
        draft = cloneFromState(s);
        syncedRev = s.config_rev;
        mustRebuild = true;
    }
    if (builtLang !== lang) {
        builtLang = lang;
        mustRebuild = true;
    }
    if (mustRebuild)
        rebuildTable(s);
    updateSetupControls(s);
}
export function initSetup() {
    $("setup-add").addEventListener("click", addNozzle);
    $("setup-discard").addEventListener("click", () => {
        dirty = false;
        if (app.state) {
            draft = cloneFromState(app.state);
            syncedRev = app.state.config_rev;
            rebuildTable(app.state);
            updateSetupControls(app.state);
        }
    });
    $("setup-apply").addEventListener("click", async () => {
        const s = app.state;
        if (!s || validateDraft(draft, s))
            return;
        if (await send({ cmd: "set_nozzle_config", nozzles: draft })) {
            dirty = false;
            syncedRev = -1; // sync cleanly on next SSE snapshot
        }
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
