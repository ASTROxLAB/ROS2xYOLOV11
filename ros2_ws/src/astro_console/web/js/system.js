// System page for the technician: checks, diagnostic values, recording and turning off the computer.
import { send } from "./api.js";
import { closeConfirm, confirmAction } from "./confirm.js";
import { currentLang, t } from "./i18n.js";
import { CHECK_KEYS } from "./text.js";
import { $, icon } from "./util.js";
// icon per check name from web_gateway.py
const CHECK_ICONS = {
    "Spray control": "i-chip",
    Vision: "i-eye",
    "Valve board": "i-nozzle",
    "Emergency stop": "i-estop",
    Boom: "i-updown",
    Speed: "i-gauge",
    "Tractor profile": "i-sliders",
    "Camera view": "i-camera",
};
// cards are rebuilt only when a check or the language changes
let shownChecks = "";
let shownTelemetry = "";
let shownRecord = "";
let shownDiag = "";
function checkCard(c) {
    const li = document.createElement("li");
    li.className = c.ok ? "ok" : "bad";
    const tile = document.createElement("span");
    tile.className = "cicon";
    tile.append(icon(CHECK_ICONS[c.name] ?? "i-chip"));
    const text = document.createElement("div");
    text.className = "ctext";
    const name = document.createElement("div");
    name.className = "cname";
    const key = CHECK_KEYS[c.name];
    name.textContent = key ? t(key) : c.name;
    const detail = document.createElement("div");
    detail.className = "cdetail";
    detail.textContent = c.detail;
    text.append(name, detail);
    const pill = document.createElement("span");
    pill.className = `pill ${c.ok ? "ok" : "bad"}`;
    pill.append(icon(c.ok ? "i-check" : "i-alert"), c.ok ? t("ok_pill") : t("check_pill"));
    li.append(tile, text, pill);
    return li;
}
export function renderSystem(s) {
    const checks = currentLang() + JSON.stringify(s.checks);
    if (checks !== shownChecks) {
        shownChecks = checks;
        $("checks").replaceChildren(...s.checks.map(checkCard));
    }
    $("sysdot").hidden = s.checks.every((c) => c.ok);
    $("screens").textContent = t("screens_n", { n: s.screens });
    renderTelemetry(s);
    renderRecordData(s);
    // Details: name / value pairs, in columns on a wide screen.
    const rows = Object.entries(s.diag);
    if (s.diag_message)
        rows.unshift(["message", s.diag_message]);
    const diag = JSON.stringify(rows);
    if (diag !== shownDiag) {
        shownDiag = diag;
        $("diag").replaceChildren(...rows.map(([k, v]) => {
            const item = document.createElement("div");
            const name = document.createElement("span");
            name.className = "k";
            name.textContent = k.replace(/_/g, " ");
            const value = document.createElement("span");
            value.className = "v";
            value.textContent = v;
            item.append(name, value);
            return item;
        }));
    }
    renderPower(s);
}
// automatic 1 Hz FPS + power + temperature telemetry card
function renderTelemetry(s) {
    const tm = s.telemetry;
    if (!tm)
        return;
    $("hwfile").textContent = tm.file;
    const dl = $("hw-download");
    if (tm.file_name)
        dl.download = tm.file_name;
    const engineStr = tm.backend
        ? `${tm.backend}${tm.device ? ` · ${tm.device}` : ""}${tm.batch2 !== null ? (tm.batch2 ? " (batch 2)" : " (batch 1)") : ""}`
        : "—";
    const fpsStr = tm.pipeline_fps !== null
        ? `${tm.pipeline_fps.toFixed(1)} FPS${tm.avg_fps !== null ? ` (avg ${tm.avg_fps.toFixed(1)})` : ""}`
        : "—";
    const camFpsStr = tm.cam0_fps !== null || tm.cam1_fps !== null
        ? `${tm.cam0_fps !== null ? tm.cam0_fps.toFixed(1) : "—"} / ${tm.cam1_fps !== null ? tm.cam1_fps.toFixed(1) : "—"} FPS`
        : "—";
    const latStr = tm.infer_ms !== null || tm.total_ms !== null
        ? `${tm.infer_ms !== null ? `${tm.infer_ms.toFixed(2)} ms` : "—"} / ${tm.total_ms !== null ? `${tm.total_ms.toFixed(2)} ms` : "—"}`
        : "—";
    const powerStr = tm.power_w !== null
        ? `${tm.power_w.toFixed(2)} W${tm.avg_power_w !== null ? ` (avg ${tm.avg_power_w.toFixed(2)} W, max ${(tm.max_power_w ?? tm.power_w).toFixed(2)} W)` : ""}`
        : tm.power_source === "rapl_no_perm"
            ? t("hw_perm_hint")
            : "—";
    const cpuStr = tm.cpu_temp_c !== null ? `${tm.cpu_temp_c.toFixed(1)} °C` : "—";
    const gpuStr = tm.gpu_temp_c !== null ? `${tm.gpu_temp_c.toFixed(1)} °C` : "—";
    const tempStr = tm.cpu_temp_c !== null || tm.gpu_temp_c !== null
        ? `${cpuStr} / ${gpuStr}${tm.max_temp_c !== null ? ` (max ${tm.max_temp_c.toFixed(1)} °C)` : ""}`
        : "—";
    const rows = [
        [t("hw_backend"), engineStr],
        [t("hw_fps"), fpsStr],
        [t("hw_cam_fps"), camFpsStr],
        [t("hw_latency"), latStr],
        [t("hw_power"), powerStr],
        [t("hw_temp"), tempStr],
        [t("hw_samples"), String(tm.samples)],
    ];
    const key = currentLang() + JSON.stringify(rows);
    if (key !== shownTelemetry) {
        shownTelemetry = key;
        $("hwdata").replaceChildren(...rows.map(([k, v]) => {
            const item = document.createElement("div");
            const name = document.createElement("span");
            name.className = "k";
            name.textContent = k;
            const value = document.createElement("span");
            value.className = "v";
            value.textContent = v;
            item.append(name, value);
            return item;
        }));
    }
}
// recording card
function renderRecordData(s) {
    const pill = $("recpill");
    pill.className = `pill ${s.record.active ? "ok" : ""}`;
    pill.textContent = s.record.active ? t("rec_status_active") : t("rec_status_idle");
    $("recfolder").textContent = s.recording;
    const last = s.record.last;
    const rows = [
        [t("rec_records"), String(s.record.count)],
        [t("rec_detections"), String(s.record.total_detections)],
    ];
    if (last) {
        const activeCh = [];
        for (let k = 0; k < s.max_channels; k++)
            if (last.solenoid_bitmask & (1 << k))
                activeCh.push(k + 1);
        const maskStr = `0x${last.solenoid_bitmask.toString(16).toUpperCase().padStart(6, "0")}${activeCh.length ? ` (CH ${activeCh.join(", ")})` : ""}`;
        rows.push([t("rec_last_mode"), t(last.target_mode === "crop" ? "crops" : "weeds")], [t("rec_last_spraying"), t(last.spraying_enabled ? "yes" : "no")], [t("rec_last_boom"), t(`b_${last.boom_state}`)], [t("rec_last_mask"), maskStr], [t("rec_last_speed"), `${last.speed_mps.toFixed(2)} m/s`], [t("rec_last_det"), String(last.detection_count)]);
    }
    const key = currentLang() + JSON.stringify(rows);
    if (key !== shownRecord) {
        shownRecord = key;
        const box = $("recdata");
        box.replaceChildren(...rows.map(([k, v]) => {
            const item = document.createElement("div");
            const name = document.createElement("span");
            name.className = "k";
            name.textContent = k;
            const value = document.createElement("span");
            value.className = "v";
            value.textContent = v;
            item.append(name, value);
            return item;
        }));
        $("recnone").hidden = last !== null;
    }
}
// turning off: only on the tractor and only while spraying is off
function renderPower(s) {
    const note = s.poweroff === "off"
        ? "power_note_off"
        : s.poweroff === "no_permission"
            ? "power_note_perm"
            : s.switched_on
                ? "power_note_spraying"
                : "power_note_ready";
    $("power-note").textContent = t(note);
    $("poweroff").disabled = s.poweroff !== "ready" || s.switched_on || !s.connected;
    if (s.switched_on)
        closeConfirm("poweroff");
}
export function initSystem() {
    $("hw-reset").addEventListener("click", () => void send({ cmd: "reset_telemetry" }));
    $("poweroff").addEventListener("click", async () => {
        const yes = await confirmAction({
            tag: "poweroff",
            title: t("confirm_off_title"),
            text: t("confirm_off_text"),
            yes: t("confirm_off_yes"),
            no: t("confirm_no"),
            focus: "no",
            icon: "i-power",
        });
        if (yes && (await send({ cmd: "poweroff" })))
            $("offbox").hidden = false;
    });
}
