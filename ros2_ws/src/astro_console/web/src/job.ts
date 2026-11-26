// This job: sprays, spray saved and time spent spraying since the last "New job" (counted by web_gateway.py).
// Shown at the bottom of the controls card when the screen has room for it (see .jobspace in css/run.css).

import { send } from "./api.js";
import { t } from "./i18n.js";
import type { TractorState } from "./types.js";
import { $ } from "./util.js";

function duration(seconds: number): string {
  return seconds < 60 ? t("unit_s", { n: seconds }) : t("unit_min", { n: Math.round(seconds / 60) });
}

/** The three numbers, from the newest state. */
export function renderJob(s: TractorState): void {
  $("job-sprays").textContent = String(s.job.sprays);
  // spray saved: the share of nozzle time that stayed closed, compared with spraying everything
  $("job-saved").textContent = s.job.saving_pct === null ? "—" : `${Math.round(s.job.saving_pct)} %`;
  $("job-time").textContent = duration(s.job.spraying_s);
}

/** New job: starts counting again (for the next field). */
export function initJob(): void {
  $("newjob").addEventListener("click", () => void send({ cmd: "reset_job" }));
}
