// Turned page (Rotate -> html[data-rotate="landscape"]): moves .app with a GPU translate3d transform instead of
// browser scrollTop. Inside a rotate(90deg) box, WebKit's UIScrollView and scroll-anchoring misread the swapped axes,
// snapping or creeping scrollTop back down on every swipe and live 10 Hz update; touchmove preventDefault() also stops
// the iOS Captive Wi-Fi modal sheet from bouncing or stealing the gesture.
import { $ } from "./util.js";
const TAP_SLOP_PX = 10; // a finger that moves further is scrolling, not tapping (as in controls.ts)
const FLICK_MS = 100; // finger speed over the last 100 ms determines momentum
const REST_MS = 60; // a finger resting this long before lifting does not flick
const GLIDE_KEEP_PER_MS = 0.9975; // momentum decay per ms
const GLIDE_MIN = 0.02; // px per ms: slower than this, momentum stops
const QUIET_CLICK_MS = 400; // suppress synthetic click right after a swipe or glide stop
let resetFn = null;
/** Jump back to the top of the turned page (tab switch or leaving Rotate). */
export function resetRotatedScroll() {
    resetFn?.();
}
function findTouch(list, id) {
    for (let i = 0; i < list.length; i++) {
        const item = list.item(i);
        if (item && item.identifier === id)
            return item;
    }
    return null;
}
function isInteractiveDragOrOverlay(target) {
    return target instanceof Element && !!target.closest(".zone-handle, .zone-line-knob, .overlay");
}
export function initSwipe() {
    const root = document.documentElement;
    const page = $("app");
    let touchId = null;
    let startX = 0;
    let startY = 0;
    let lastX = 0;
    let swiping = false;
    let pos = 0;
    let track = [];
    let glide = 0;
    let gliding = false;
    let stopper = false;
    let quietUntil = 0;
    const rotated = () => root.dataset.rotate === "landscape";
    const maxScroll = () => Math.max(0, page.offsetHeight - document.body.clientHeight);
    const applyPos = (next) => {
        const clamped = Math.min(maxScroll(), Math.max(0, next));
        const moved = clamped !== pos;
        pos = clamped;
        page.style.transform = pos > 0 ? `translate3d(0, ${-pos}px, 0)` : "";
        return moved;
    };
    const stopGlide = () => {
        cancelAnimationFrame(glide);
        gliding = false;
    };
    resetFn = () => {
        stopGlide();
        touchId = null;
        swiping = false;
        pos = 0;
        page.style.transform = "";
    };
    // The page is drawn turned 90 deg clockwise: a finger moving right (increasing clientX) scrolls toward the bottom.
    const glideOn = (speed) => {
        let then = performance.now();
        gliding = true;
        const step = (now) => {
            if (!rotated()) {
                resetFn?.();
                return;
            }
            const dt = Math.min(64, Math.max(0, now - then));
            then = now;
            speed *= GLIDE_KEEP_PER_MS ** dt;
            if (applyPos(pos + speed * dt) && Math.abs(speed) > GLIDE_MIN)
                glide = requestAnimationFrame(step);
            else
                gliding = false;
        };
        glide = requestAnimationFrame(step);
    };
    if (typeof ResizeObserver !== "undefined") {
        const ro = new ResizeObserver(() => {
            if (!rotated()) {
                if (pos !== 0)
                    resetFn?.();
                return;
            }
            const max = maxScroll();
            if (pos > max)
                applyPos(max);
        });
        ro.observe(page);
        ro.observe(document.body);
    }
    window.addEventListener("scroll", () => {
        if (rotated() && (window.scrollX !== 0 || window.scrollY !== 0))
            window.scrollTo(0, 0);
    });
    document.addEventListener("touchstart", (e) => {
        stopper = gliding;
        stopGlide();
        quietUntil = 0;
        if (!rotated() || e.touches.length !== 1 || isInteractiveDragOrOverlay(e.target)) {
            touchId = null;
            swiping = false;
            return;
        }
        const t = e.touches[0];
        touchId = t.identifier;
        startX = t.clientX;
        startY = t.clientY;
        lastX = t.clientX;
        swiping = false;
        track = [{ t: e.timeStamp, x: t.clientX }];
    }, { passive: true });
    document.addEventListener("touchmove", (e) => {
        if (!rotated())
            return;
        if (isInteractiveDragOrOverlay(e.target))
            return;
        // Block iOS Captive Wi-Fi modal sheet bounce / dismiss and WebView swipe-back before native recognizers lock on.
        if (e.cancelable)
            e.preventDefault();
        if (touchId === null || e.touches.length !== 1) {
            touchId = null;
            swiping = false;
            return;
        }
        const t = findTouch(e.touches, touchId);
        if (!t)
            return;
        if (!swiping) {
            const dx0 = t.clientX - startX;
            const dy0 = t.clientY - startY;
            if (Math.hypot(dx0, dy0) <= TAP_SLOP_PX)
                return;
            swiping = true;
            window.dispatchEvent(new Event("astro-swipe"));
            const firstStep = dx0 - Math.sign(dx0) * Math.min(Math.abs(dx0), TAP_SLOP_PX);
            if (firstStep !== 0)
                applyPos(pos + firstStep);
            lastX = t.clientX;
            track = [{ t: e.timeStamp, x: t.clientX }];
            return;
        }
        applyPos(pos + (t.clientX - lastX));
        lastX = t.clientX;
        track.push({ t: e.timeStamp, x: t.clientX });
        while (track.length > 2 && e.timeStamp - track[0].t > FLICK_MS)
            track.shift();
    }, { passive: false });
    document.addEventListener("touchend", (e) => {
        if (touchId === null || !findTouch(e.changedTouches, touchId))
            return;
        touchId = null;
        if (swiping || stopper)
            quietUntil = performance.now() + QUIET_CLICK_MS;
        if (!swiping)
            return;
        swiping = false;
        const first = track[0];
        const last = track[track.length - 1];
        const flick = first && last && e.timeStamp - last.t < REST_MS && last.t > first.t
            ? (last.x - first.x) / (last.t - first.t)
            : 0;
        if (Math.abs(flick) > GLIDE_MIN)
            glideOn(flick);
    }, { passive: true });
    document.addEventListener("touchcancel", (e) => {
        if (touchId !== null && findTouch(e.changedTouches, touchId)) {
            touchId = null;
            swiping = false;
        }
    }, { passive: true });
    document.addEventListener("wheel", (e) => {
        if (!rotated() || isInteractiveDragOrOverlay(e.target))
            return;
        if (e.cancelable)
            e.preventDefault();
        stopGlide();
        const delta = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
        applyPos(pos + delta);
    }, { passive: false });
    // The end of a swipe, or a touch that stopped a glide, is not a tap: a button or link under the finger does nothing.
    page.addEventListener("click", (e) => {
        if (performance.now() < quietUntil) {
            e.preventDefault();
            e.stopPropagation();
        }
    }, true);
}
