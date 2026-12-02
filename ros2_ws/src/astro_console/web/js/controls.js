// Run page controls: Start / Stop (hold 1 s to start, STOP asks first), Weeds / Crops, Boom and Record.
import { send } from "./api.js";
import { closeConfirm, confirmAction } from "./confirm.js";
import { t } from "./i18n.js";
import { app } from "./state.js";
import { $ } from "./util.js";
const HOLD_TO_START_MS = 1000; // spraying starts only after a 1 s press (no accidental start)
const BOOM_REPEAT_MS = 200; // the boom keeps moving only while this repeats (web_console stops it after 0.6 s)
// A finger that moves this far is scrolling the page, not pressing: Start is not held, the boom stops. A finger is
// never captured or held back on these buttons, so a swipe that starts on one still scrolls the page.
const SCROLL_CANCEL_PX = 10;
const isRecording = (s) => s.recording !== "idle" && !s.recording.startsWith("error");
// controls from the newest state
export function renderControls(s) {
    const power = $("power");
    power.disabled = !s.connected && !s.switched_on; // STOP stays available: switching off is always safe
    power.classList.toggle("start", !s.switched_on);
    power.classList.toggle("stop", s.switched_on);
    $("power-use").setAttribute("href", s.switched_on ? "#i-stop" : "#i-play");
    if (!app.holding)
        $("power-label").textContent = s.switched_on ? t("power_stop") : t("power_start");
    if (!s.switched_on)
        closeConfirm("stop"); // already stopped (emergency stop, fault, another screen)
    for (const m of ["weed", "crop"])
        $(`mode-${m}`).setAttribute("aria-checked", String(s.mode === m));
    $("boomstate").textContent = t(`b_${s.boom}`);
    const recording = isRecording(s);
    $("record").classList.toggle("on", recording);
    $("record-label").textContent = recording ? t("rec_stop") : t("rec_start");
    $("record-use").setAttribute("href", recording ? "#i-stop" : "#i-rec");
    // recording: folder name and record count, errors in full
    const recpath = $("recpath");
    const folder = s.recording.split("/").pop() ?? "";
    recpath.textContent = recording
        ? s.record.count > 0
            ? `${folder} · ${s.record.count}`
            : folder
        : s.recording.startsWith("error")
            ? s.recording
            : "";
    recpath.title = recpath.textContent ? s.recording : "";
}
// no connection: Start locked, STOP still works
export function renderControlsLost() {
    const on = app.state?.switched_on ?? false; // last known state
    $("power").disabled = !on; // Start is locked, STOP is not
    if (!on) {
        if (!app.holding)
            $("power-label").textContent = t("power_start");
        closeConfirm("stop");
    }
}
// STOP asks first, a second tap or Enter stops
async function askStop() {
    const yes = await confirmAction({
        tag: "stop",
        title: t("confirm_stop_title"),
        text: t("confirm_stop_text"),
        yes: t("power_stop"),
        no: t("confirm_keep"),
        focus: "yes",
        icon: "i-stop",
    });
    if (yes)
        await send({ cmd: "enable", on: false });
}
// render() redraws the page, used when a Start hold ends
export function initControls(render) {
    initPower(render);
    for (const m of ["weed", "crop"])
        $(`mode-${m}`).addEventListener("click", () => void send({ cmd: "mode", mode: m }));
    boomButton("raise", "raise");
    boomButton("lower", "lower");
    $("record").addEventListener("click", () => {
        if (app.state)
            void send({ cmd: "record", on: !isRecording(app.state) });
    });
}
function initPower(render) {
    const power = $("power");
    let holdStart = 0;
    let holdFrame = 0;
    let startX = 0;
    let startY = 0;
    const endHold = () => {
        app.holding = false;
        cancelAnimationFrame(holdFrame);
        power.style.setProperty("--p", "0");
        if (app.state)
            render();
    };
    power.addEventListener("pointerdown", (e) => {
        const s = app.state;
        if (!s || power.disabled)
            return;
        const touch = e.pointerType === "touch";
        if (s.switched_on) {
            if (!touch)
                e.preventDefault(); // no mouse-down focus on STOP afterwards: the box's red button keeps the focus
            void askStop();
            return;
        }
        app.holding = true;
        holdStart = performance.now();
        startX = e.clientX;
        startY = e.clientY;
        if (!touch)
            power.setPointerCapture(e.pointerId);
        $("power-label").textContent = t("power_hold");
        const step = (now) => {
            if (!app.holding)
                return;
            const p = Math.min(1, (now - holdStart) / HOLD_TO_START_MS);
            power.style.setProperty("--p", String(p)); // the fill grows while held
            if (p >= 1) {
                endHold();
                navigator.vibrate?.(60);
                void send({ cmd: "enable", on: true });
                return;
            }
            holdFrame = requestAnimationFrame(step);
        };
        holdFrame = requestAnimationFrame(step);
    });
    power.addEventListener("pointermove", (e) => {
        if (app.holding && Math.hypot(e.clientX - startX, e.clientY - startY) > SCROLL_CANCEL_PX)
            endHold();
    });
    for (const ev of ["pointerup", "pointercancel", "lostpointercapture"])
        power.addEventListener(ev, () => {
            if (app.holding)
                endHold(); // let go too early: nothing starts
        });
    window.addEventListener("astro-swipe", () => {
        if (app.holding)
            endHold();
    });
    power.addEventListener("keydown", (e) => {
        // keyboard: Enter / Space starts (no hold on a keyboard) or asks to stop
        if ((e.key === "Enter" || e.key === " ") && app.state && !power.disabled) {
            e.preventDefault();
            if (app.state.switched_on)
                void askStop();
            else
                void send({ cmd: "enable", on: true });
        }
    });
}
// boom: hold to move, the command repeats while pressed and STOP is sent on release
function boomButton(id, dir) {
    const b = $(id);
    let timer = 0;
    let press = 0;
    let startX = 0;
    let startY = 0;
    const stop = () => {
        if (!timer)
            return;
        clearInterval(timer);
        timer = 0;
        b.classList.remove("held");
        void send({ cmd: "boom", dir: "stop", press });
    };
    b.addEventListener("pointerdown", (e) => {
        if (timer)
            return;
        press = Math.floor(Math.random() * 2 ** 31);
        startX = e.clientX;
        startY = e.clientY;
        if (e.pointerType !== "touch")
            b.setPointerCapture(e.pointerId);
        b.classList.add("held");
        void send({ cmd: "boom", dir, press });
        timer = window.setInterval(() => void send({ cmd: "boom", dir, press }), BOOM_REPEAT_MS);
    });
    b.addEventListener("pointermove", (e) => {
        if (timer && Math.hypot(e.clientX - startX, e.clientY - startY) > SCROLL_CANCEL_PX)
            stop();
    });
    for (const ev of ["pointerup", "pointercancel", "lostpointercapture"])
        b.addEventListener(ev, stop);
    window.addEventListener("astro-swipe", stop);
    window.addEventListener("blur", stop);
}
