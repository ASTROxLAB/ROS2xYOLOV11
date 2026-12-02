// State in (server-sent events), commands out, the access code and the toasts.
import { t, tryT } from "./i18n.js";
import { app } from "./state.js";
import { $, load, save } from "./util.js";
const STALE_MS = 2500; // no update for this long = connection lost
const REOPEN_MS = 4000; // still nothing: open a new stream
const QUIET = new Set(["boom_move", "boom_stop", "boom_late"]); // boom repeats: no toast
let code = load("sprayerCode") ?? "";
let toastTimer = 0;
// short message at the bottom, errors stay longer
export function toast(text, isError = false) {
    const el = $("toast");
    el.textContent = text;
    el.classList.toggle("err", isError);
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = window.setTimeout(() => (el.hidden = true), isError ? 4500 : 1800);
}
// send one command and show the answer, true when accepted
export async function send(body) {
    try {
        const r = await fetch("/api/cmd", {
            method: "POST",
            headers: { "Content-Type": "application/json", "X-Access-Code": code },
            body: JSON.stringify(body),
        });
        const reply = await r
            .json()
            .catch(() => ({ ok: false, key: "bad", msg: r.statusText }));
        if (r.status === 401) {
            $("codebox").hidden = false;
            $("code").focus();
            return false;
        }
        if (!r.ok) {
            toast(reply.key === "switch_off_first"
                ? t("t_switch_off_first")
                : reply.key === "nozzle_disabled"
                    ? t("t_nozzle_disabled")
                    : `${t("t_refused")}: ${reply.msg}`, true);
            return false;
        }
        if (!QUIET.has(reply.key))
            toast(tryT(`t_${reply.key}`, reply.msg, {
                n: "nozzle" in body ? body.nozzle : "",
            }));
        return true;
    }
    catch {
        toast(t("t_noconn"), true);
        return false;
    }
}
// onState() on every update, onLost() while nothing arrives for 2.5 s
export function connect(onState, onLost) {
    let events;
    let opened = 0;
    const open = () => {
        events?.close();
        opened = Date.now();
        events = new EventSource("/api/events");
        events.onmessage = (e) => {
            try {
                app.state = JSON.parse(e.data);
            }
            catch {
                return;
            }
            app.lastUpdate = Date.now();
            onState();
        };
    };
    // A stream that fails reconnects by itself, but one that only goes quiet (Wi-Fi dropped, phone asleep) would
    // wait for ever: then open a new one.
    window.setInterval(() => {
        const now = Date.now();
        if (now - app.lastUpdate > STALE_MS)
            onLost();
        if (now - app.lastUpdate > REOPEN_MS && now - opened > REOPEN_MS)
            open();
    }, 500);
    open();
}
// access code box, opened on 401, the code is kept on this tablet
export function initAccessCode() {
    $("codeform").addEventListener("submit", (e) => {
        e.preventDefault();
        code = $("code").value.trim();
        save("sprayerCode", code);
        $("codebox").hidden = true;
        toast(t("code_saved"));
    });
}
