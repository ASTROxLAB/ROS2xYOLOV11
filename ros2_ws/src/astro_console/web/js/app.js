// Start-up of the tablet page: state comes in on /api/events, commands go out on /api/cmd.
// Text is always set with textContent, never innerHTML.
// Edit the .ts files, then `npm run build` writes web/js/ for the tablet.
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
import { initSwipe } from "./swipe.js";
import { initSystem, renderSystem } from "./system.js";
// redraw every page from the newest state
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
// nothing heard from the tractor: say so and lock Start
function renderLost() {
    renderBannerLost();
    renderControlsLost();
}
// after a language change
function applyLanguage() {
    translatePage();
    renderProblems();
    if (app.state)
        render();
    else
        renderLost();
}
// keep the screen on (browsers only allow it on https or localhost)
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
initSwipe();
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
