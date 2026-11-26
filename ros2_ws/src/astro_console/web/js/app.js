// Sprayer operator app: start-up. State arrives from the tractor as Server-Sent Events (/api/events); commands go
// to /api/cmd. Each part of the page has its own module:
//
//   text.ts      every sentence, Khmer + English          i18n.ts      language, t()
//   api.ts       live state in, commands out, access code  types.ts     what the tractor sends and accepts
//   state.ts     the values several modules share          util.ts      small helpers
//   banner.ts    status banner, connection dot            controls.ts  Start / Stop, Weeds / Crops, Boom, Record
//   cameras.ts   camera pictures, nozzle lights, Nozzle test
//   guide.ts     How to use page                          system.ts    System page, turning off the Jetson
//   nav.ts       page tabs, language and Day / Night switches
//   confirm.ts   the "Are you sure?" box (STOP spraying, turning off)
//   job.ts       This job: sprays, spray saved, time spraying, New job
//
// All text is set with textContent (never innerHTML), so names from the tractor cannot inject markup.
// Edit these .ts files, then `npm run build` (in the astro_console folder) writes web/js/*.js for the tablet.
import { connect, initAccessCode } from "./api.js";
import { renderBanner, renderBannerLost } from "./banner.js";
import { initCameras, renderCams } from "./cameras.js";
import { initConfirm } from "./confirm.js";
import { initControls, renderControls, renderControlsLost } from "./controls.js";
import { initGuide, renderGuide, renderProblems } from "./guide.js";
import { translatePage } from "./i18n.js";
import { initJob, renderJob } from "./job.js";
import { initNav } from "./nav.js";
import { initSetup, renderSetup } from "./setup.js";
import { app } from "./state.js";
import { initSystem, renderSystem } from "./system.js";
/** Redraws every page from the newest state. */
function render() {
    const s = app.state;
    if (!s)
        return;
    renderBanner(s);
    renderControls(s);
    renderJob(s);
    renderCams(s);
    renderSetup(s);
    renderGuide(s);
    renderSystem(s);
}
/** Nothing heard from the tractor for a while: say so, and lock Start. */
function renderLost() {
    renderBannerLost();
    renderControlsLost();
}
/** After a language change: every fixed text, the problem table, then the live parts. */
function applyLanguage() {
    translatePage();
    renderProblems();
    if (app.state)
        render();
    else
        renderLost();
}
// Ask the tablet to keep its screen on (browsers allow it only on https:// or on the Jetson itself; elsewhere set
// the tablet's own "Stay awake" option).
let wakeLock = null;
async function keepScreenOn() {
    try {
        if ("wakeLock" in navigator && !wakeLock) {
            wakeLock = await navigator.wakeLock.request("screen");
            wakeLock.addEventListener("release", () => (wakeLock = null));
        }
    }
    catch {
        /* not allowed here: the screen may sleep */
    }
}
document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible")
        void keepScreenOn();
});
document.addEventListener("pointerdown", () => void keepScreenOn(), { once: true });
initNav(applyLanguage);
initConfirm();
initControls(render);
initJob();
initCameras();
initSetup();
initGuide();
initSystem();
initAccessCode();
applyLanguage();
connect(render, renderLost);
