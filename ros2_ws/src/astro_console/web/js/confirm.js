// "Are you sure?" box. One at a time; No, a tap outside or Escape cancels.
import { $ } from "./util.js";
let open = null;
// true for the red button, false for anything else
export function confirmAction(o) {
    open?.answer(false);
    $("confirm-title").textContent = o.title;
    $("confirm-text").textContent = o.text;
    $("confirm-yes").textContent = o.yes;
    $("confirm-no").textContent = o.no;
    $("confirm-use").setAttribute("href", `#${o.icon}`);
    const box = $("confirmbox");
    box.hidden = false;
    $(o.focus === "yes" ? "confirm-yes" : "confirm-no").focus();
    return new Promise((resolve) => {
        open = {
            tag: o.tag,
            answer: (yes) => {
                open = null;
                box.hidden = true;
                resolve(yes);
            },
        };
    });
}
// close the box if it shows this question
export function closeConfirm(tag) {
    if (open?.tag === tag)
        open.answer(false);
}
export function initConfirm() {
    $("confirm-yes").addEventListener("click", () => open?.answer(true));
    $("confirm-no").addEventListener("click", () => open?.answer(false));
    $("confirmbox").addEventListener("click", (e) => {
        if (e.target === e.currentTarget)
            open?.answer(false); // tap outside the box
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape")
            open?.answer(false);
    });
}
