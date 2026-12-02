// How to use page: the steps, the problem table, the support contact and Print (one page).

import { toast } from "./api.js";
import { t } from "./i18n.js";
import type { TextKey } from "./text.js";
import type { TractorState } from "./types.js";
import { $, IN_APP_VIEW } from "./util.js";

// what the screen says -> what to do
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

// parts that depend on the tractor: speed (step 8) and support contact
export function renderGuide(s: TractorState): void {
  const speed = parseFloat(s.diag.speed_mps ?? "");
  $("g-s8").textContent =
    Number.isFinite(speed) && speed > 0 ? t("g_s8", { kmh: (speed * 3.6).toFixed(1) }) : t("g_s8_any");
  const support = $("support");
  support.hidden = !s.support;
  support.textContent = s.support ? t("support", { contact: s.support }) : "";
}

export function initGuide(): void {
  $("print").addEventListener("click", () => {
    if (IN_APP_VIEW) toast(t("t_print_here", { url: location.origin }), true); // window.print() does nothing there
    else window.print();
  });
}
