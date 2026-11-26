// The "Are you sure?" box for actions that need a second tap: STOP spraying and turning off the Jetson.
// One box at a time. "No", a tap outside the box or Escape cancels; the box also closes by itself when its
// question no longer applies (closeConfirm), e.g. spraying already stopped while "Stop spraying?" was open.

import { $ } from "./util.js";

export interface ConfirmOptions {
  /** Which question this is, so closeConfirm(tag) can withdraw it. */
  tag: "stop" | "poweroff" | "reset_config" | "save_line";
  title: string;
  text: string;
  yes: string;
  no: string;
  /** The button Enter presses: "yes" where speed matters (STOP), "no" where caution does (turning off). */
  focus: "yes" | "no";
  /** Icon in the red circle (a sprite id). */
  icon: string;
}

let open: { tag: ConfirmOptions["tag"]; answer: (yes: boolean) => void } | null = null;

/** Opens the box; resolves true for the red button, false for anything else. */
export function confirmAction(o: ConfirmOptions): Promise<boolean> {
  open?.answer(false);
  $("confirm-title").textContent = o.title;
  $("confirm-text").textContent = o.text;
  $("confirm-yes").textContent = o.yes;
  $("confirm-no").textContent = o.no;
  $<SVGUseElement>("confirm-use").setAttribute("href", `#${o.icon}`);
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

/** Withdraws the question tag if it is open (answer: no). */
export function closeConfirm(tag: ConfirmOptions["tag"]): void {
  if (open?.tag === tag) open.answer(false);
}

export function initConfirm(): void {
  $("confirm-yes").addEventListener("click", () => open?.answer(true));
  $("confirm-no").addEventListener("click", () => open?.answer(false));
  $("confirmbox").addEventListener("click", (e) => {
    if (e.target === e.currentTarget) open?.answer(false); // tap outside the box
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") open?.answer(false);
  });
}
