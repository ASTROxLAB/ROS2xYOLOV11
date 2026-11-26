// How to use page: the 11 steps (fixed text in index.html + text.ts), the problem table, the support contact and
// the Print button (the page prints as a one-page operator sheet).

import { t } from "./i18n.js";
import type { TextKey } from "./text.js";
import type { TractorState } from "./types.js";
import { $ } from "./util.js";

/** Problem table rows: what the screen says -> what to do. */
const PROBLEMS: [TextKey, TextKey][] = [
  ["r_boom", "a_boom"],
  ["r_estop", "a_estop"],
  ["r_board", "a_board"],
  ["r_vision", "a_vision"],
  ["r_speed", "a_speed"],
  ["r_fault", "a_fault"],
  ["r_lost", "a_lost"],
  ["r_noctl", "a_noctl"],
  ["p_nozzle_r", "p_nozzle_a"],
];

/** The problem table, in the current language. */
export function renderProblems(): void {
  $("problems").replaceChildren(
    ...PROBLEMS.map(([problem, todo]) => {
      const tr = document.createElement("tr");
      const c1 = document.createElement("td");
      c1.textContent = t(problem, { code: "…" });
      const c2 = document.createElement("td");
      c2.textContent = t(todo);
      tr.append(c1, c2);
      return tr;
    }),
  );
}

/** The parts of the guide that depend on the tractor: driving speed (step 8) and the support contact. */
export function renderGuide(s: TractorState): void {
  const speed = parseFloat(s.diag.speed_mps ?? "");
  $("g-s8").textContent =
    Number.isFinite(speed) && speed > 0 ? t("g_s8", { kmh: (speed * 3.6).toFixed(1) }) : t("g_s8_any");
  const support = $("support");
  support.hidden = !s.support;
  support.textContent = s.support ? t("support", { contact: s.support }) : "";
}

export function initGuide(): void {
  $("print").addEventListener("click", () => window.print());
}
