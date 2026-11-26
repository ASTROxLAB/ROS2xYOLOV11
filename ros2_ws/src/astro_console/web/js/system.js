// System page (for the technician): one card per check (icon, name, detail, OK / CHECK), every diagnostic value,
// and the button that turns off the Jetson.
import { send } from "./api.js";
import { closeConfirm, confirmAction } from "./confirm.js";
import { currentLang, t } from "./i18n.js";
import { CHECK_KEYS } from "./text.js";
import { $, icon } from "./util.js";
/** Icon per check (sprite ids in index.html), by the name web_gateway.py gives the check. */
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
// What the cards show now: they are rebuilt only when a check or the language changes, not 10 times a second.
let shownChecks = "";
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
/** Check cards, the red dot on the System tab, the screen count, the details and the power card. */
export function renderSystem(s) {
    const checks = currentLang() + JSON.stringify(s.checks);
    if (checks !== shownChecks) {
        shownChecks = checks;
        $("checks").replaceChildren(...s.checks.map(checkCard));
    }
    $("sysdot").hidden = s.checks.every((c) => c.ok);
    $("screens").textContent = t("screens_n", { n: s.screens });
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
/** Recording data card: live summary from /sprayer/record/status and /sprayer/record/data (SprayRecord). */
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
/** Turn off the Jetson: only on the tractor (allowed by its service), only while spraying is off. */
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
