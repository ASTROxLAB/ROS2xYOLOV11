// This job: sprays, spray saved and time spraying since "New job" (counted in web_gateway.py).

import { send } from "./api.js";
import { t } from "./i18n.js";
import type { TractorState } from "./types.js";
import { $ } from "./util.js";

function duration(seconds: number): string {
  return seconds < 60 ? t("unit_s", { n: seconds }) : t("unit_min", { n: Math.round(seconds / 60) });
}

export function renderJob(s: TractorState): void {
  $("job-sprays").textContent = String(s.job.sprays);
  // spray saved: the share of nozzle time that stayed closed, compared with spraying everything
  $("job-saved").textContent = s.job.saving_pct === null ? "—" : `${Math.round(s.job.saving_pct)} %`;
  $("job-time").textContent = duration(s.job.spraying_s);
}

// count again for the next field
export function initJob(): void {
  $("newjob").addEventListener("click", () => void send({ cmd: "reset_job" }));
}
