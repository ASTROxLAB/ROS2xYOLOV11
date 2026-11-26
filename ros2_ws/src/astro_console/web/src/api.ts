// Talking to the tractor: live state in (Server-Sent Events on /api/events), commands out (POST /api/cmd),
// the access code, and the short messages at the bottom of the screen (toasts).

import { t, tryT } from "./i18n.js";
import { app } from "./state.js";
import type { Command, CommandReply, TractorState } from "./types.js";
import { $, load, save } from "./util.js";

const STALE_MS = 2500; // no update for this long = connection lost
const QUIET = new Set(["boom_move", "boom_stop", "boom_late"]); // sent 5 times a second while a boom button is held: no toast

let code = load("sprayerCode") ?? "";
let toastTimer = 0;

/** Shows a short message at the bottom of the screen (errors stay longer). */
export function toast(text: string, isError = false): void {
  const el = $("toast");
  el.textContent = text;
  el.classList.toggle("err", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(
    () => (el.hidden = true),
    isError ? 4500 : 1800,
  );
}

/** Sends one command; tells the operator what happened. Resolves true when the tractor accepted it. */
export async function send(body: Command): Promise<boolean> {
  try {
    const r = await fetch("/api/cmd", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Access-Code": code },
      body: JSON.stringify(body),
    });
    const reply: CommandReply = await r
      .json()
      .catch(() => ({ ok: false, key: "bad", msg: r.statusText }));
    if (r.status === 401) {
      $("codebox").hidden = false;
      $("code").focus();
      return false;
    }
    if (!r.ok) {
      toast(
        reply.key === "switch_off_first"
          ? t("t_switch_off_first")
          : reply.key === "nozzle_disabled"
            ? t("t_nozzle_disabled")
            : `${t("t_refused")}: ${reply.msg}`,
        true,
      );
      return false;
    }
    if (!QUIET.has(reply.key))
      toast(
        tryT(`t_${reply.key}`, reply.msg, {
          n: "nozzle" in body ? body.nozzle : "",
        }),
      );
    return true;
  } catch {
    toast(t("t_noconn"), true);
    return false;
  }
}

/** Listens to the tractor: onState() after each update, onLost() every 0.5 s while nothing arrives for 2.5 s. */
export function connect(onState: () => void, onLost: () => void): void {
  const events = new EventSource("/api/events");
  events.onmessage = (e: MessageEvent<string>) => {
    try {
      app.state = JSON.parse(e.data) as TractorState;
    } catch {
      return;
    }
    app.lastUpdate = Date.now();
    onState();
  };
  // EventSource reconnects by itself after errors.
  window.setInterval(() => {
    if (Date.now() - app.lastUpdate > STALE_MS) onLost();
  }, 500);
}

/** The access code box: it opens when the tractor answers 401; the code is remembered on this tablet. */
export function initAccessCode(): void {
  $("codeform").addEventListener("submit", (e) => {
    e.preventDefault();
    code = $<HTMLInputElement>("code").value.trim();
    save("sprayerCode", code);
    $("codebox").hidden = true;
    toast(t("code_saved"));
  });
}
